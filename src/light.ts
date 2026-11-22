import { instances, lines, materials, meshPool, type Lines } from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { d, std, type TgpuRoot } from 'typegpu';
import { sequence } from './blasts.ts';
import { Mode, type Blocks, type Shape } from './blocks.ts';
import { Kind, SEA, woody } from './cells.ts';
import type { Effects } from './effects.ts';
import { SEED } from './land.ts';
import { sunHeightAt } from './sky.ts';
import { facing, type Player } from './player.ts';
import * as risingOf from './rising.ts';
import type { Terrain } from './terrain.ts';

/**
 * A grey-box toy behind `?light`, "First Light": one stone monument near the spawn, lit. The player
 * spends wisps on relays, small pillars with a lamp on top; two nodes link when they stand in range
 * and in sight of each other. At first light each day the light leaves every monument and searches
 * the network, one step dimmer at each relay: the fourth relay from a source lights but passes
 * nothing on. Stars fall at night, far off; a trail of wisps leads from the nearest monument to the
 * crater, whose core the player carries back to raise a monument where they set it down or to
 * stretch an existing one's reach.
 */

/** The monuments' footprint: a 9 by 9 core in an 11 by 11 box whose ring carries a stair. */
const CORE = 9;
const BOX = 11;
/** How tall the first monument and a raised one stand over the highest ground under them. */
const TALL = { first: 70, raised: 60 };
/** Where the first monument stands: on the best footing this many cells from the spawn. */
const NEAR = [40, 120] as const;
/** The most monuments, whose thermals show motes. */
const MONUMENTS = 8;
/** The thermal over a monument: its radius, how fast it lifts at its middle and how high over the top it reaches. */
const THERMAL = { radius: 12, rise: 26, over: 150, fades: 30 };
/** How far a relay reaches, and a monument holding one, two or three stars: two nodes link within the shorter reach of the two. */
const RANGE = { relay: 260, monument: [400, 800, 1500] } as const;
/** A relay: 3 by 3 cells of stone `STONE` high with a lamp on top; its light hangs `RELAY_EYE` over its foot. */
const STONE = 6;
const RELAY_EYE = 8;
/** Wisps the player starts with, and the most relays standing at once. */
const START = 12;
const RELAYS = 32;
/** The step of the last relay the light reaches from a source: it lights, and passes nothing on. */
const LAST = 4;
/** How far light runs out of the last relay along its other links before it dies: a share of the link, at most `most` cells. */
const DRY = { share: 0.3, most: 70 };
/**
 * The ground the dawn light reaches, where a hearth may be staked: a column within `SHINES[step]`
 * cells of a node the light reaches at that step from its source, a monument at 0, whose ground
 * stands in sight of the node's light.
 */
const SHINES = [200, 160, 130, 100, 70] as const;
/**
 * While the player carries a gable, motes glimmer over ground a hearth may be staked on: one over a
 * column in each `spacing` cells out to `radius`, all of them within `near` and fewer further off,
 * so they lie about as thick on the screen near and far. Each hangs `over` cells above the ground,
 * rises `rise` cells over a life of `life` seconds, and at its brightest shines `glow` and is as big
 * as `size` of its distance from the eye, by day and by night, so it stays a point near and far. The
 * ground is read for at most `budget` milliseconds a frame, and the motes fade in and out over
 * `fades` seconds.
 *
 * Under a high sun, from `high[0]` to `high[1]` of the sun's height, they read against bright land:
 * as much as `sunlit.glow` brighter and `sunlit.size` bigger, two to a column within
 * `sunlit.close` cells, and twinkling down by as much as `sunlit.twinkle` once
 * every `sunlit.every` seconds.
 */
const GLIMMER = {
  spacing: 8,
  radius: 360,
  near: 60,
  over: [1.4, 3.2],
  rise: 1.6,
  life: [2.5, 4.5],
  glow: { day: 9, night: 2 },
  size: { day: 0.0026, night: 0.0016 },
  budget: 1,
  fades: 0.5,
  high: [0.25, 0.45],
  sunlit: { glow: 0.7, size: 0.5, close: 80, twinkle: 0.65, every: [1.6, 3] },
} as const;
const GLIMMERS = 768;
/** A glimmer's light: pale gold, dimmer than any lamp of the network. */
const GLIMMERING = [1, 0.8, 0.45] as const;
/**
 * The hearths the dawn reaches, the most at once, and a lit hearth's light, `over` cells above its
 * stone, shining `glow` by day and by night, as big as `size` of its distance from the eye and at
 * least `least` cells.
 */
const HEARTHS = 8;
const HEARTH = { over: 1.4, glow: { day: 10, night: 3.5 }, size: 0.0045, least: 0.3 } as const;
/** A monument's light hangs this far over its top. */
const BEACON = 5;
/** The hour the light sets out each day, a little before the sun clears the land, and how fast it runs, in cells a second. */
const FIRST_LIGHT = 5.05;
const PULSE = 175;
/** Ribbons for the links and a sight, the points along each, dashed lines and beads of light at once. */
const RIBBONS = 256;
/**
 * The ride along a link the dawn's light ran along: a glider within `radius` cells of it is caught,
 * drawn to `over` cells above it at `pull` of its distance a second, and carried towards `top`
 * cells a second, gaining `speeds` a second and losing `brakes` a second under S. At a node it takes
 * the lit link nearest the view within `cone`, else coasts out. A glider let go or coasted out is
 * caught again only after it leaves every stream.
 */
const RIDE = { radius: 10, over: 3, pull: 3, top: 72, speeds: 30, brakes: 45, cone: Math.cos(1.05) };
const GLOWS = 192;
const BENDS = 6;
const DASHES = 48;
const BALLS = 128;
/**
 * A ribbon's width near the eye, in cells, and the points a cell spans one cell from the eye in a
 * window about 900 points tall, to turn it into points.
 */
const WORLD = 0.35;
const SPREAD = 780;
/** A new link grows out over `GROW` seconds, the next `STAGGER` after it, `RISE` after the relay stands; warmth runs on at `WAVE` cells a second. */
const GROW = 0.3;
const STAGGER = 0.1;
const RISE = 0.08;
const WAVE = 1500;
/**
 * Where a star or a relay is set: on the land the view meets within `AIM` cells, its footprint's
 * ground climbing at most `UNEVEN` cells across, `CLEAR` cells clear of other stones, and its ghost
 * `GHOSTS` lines at most, its edges `EDGE` points wide and its cells' `CELL`.
 */
const AIM = 80;
const UNEVEN = { monument: 8, relay: 1 } as const;
const CLEAR = 4;
const GHOSTS = 520;
const EDGE = 4.5;
const CELL = 2;
/** How far off a relay can be taken back from. */
const TAKES = 40;
/** How long a light that dies takes to gutter out, and how far the comet behind a light reaches. */
const GUTTER = 0.7;
const COMET = 70;
/** The lift over a lit relay: its radius, how fast it lifts at its middle, and how high over the lamp it reaches before it fades. */
const LIFT = { radius: 12, rise: 18, over: 40, fades: 10 };
/** The ring of light round a monument as it rises: how far it spreads, in cells, and for how long; and the points round it. */
const RING = { radius: 150, lasts: 2.4 };
const ROUND = 96;
/**
 * How far the land may stand over a line between two nodes and still let them see each other: the
 * land far from the player comes from coarser maps, and a grazing line should not come and go with them.
 */
const GRAZE = 2;
/** How long a run the light gave up on takes to fade, in seconds. */
const FADES = 1.5;
/**
 * Stars: one falls on every second night, at an hour from `hours`, `away` cells from the player,
 * never within `clear` of a monument or the spawn, on land no more than `rise` cells higher or lower
 * `level` cells round. Its streak runs `streak` seconds from `high` cells over the land and `lean`
 * cells aside, and its thump travels at `sound` cells a second.
 */
const STAR = { hours: [21.5, 26.5], away: [6000, 12000], clear: 700, streak: 1.8, high: 2600, lean: 1700, sound: 300, level: 60, rise: 14 } as const;
/** The hour a night begins, for counting nights. */
const DUSK = 20;
/** What a crater holds: `wisps` wisps, `ring` cells round its middle at least and at most, read again every `every` seconds within `near` cells. */
const CRATER = { wisps: 30, ring: [10, 40] as const, every: 0.5, near: 700 };
/** How near a body catches a crater's wisp, and how near it lifts the core. */
const CATCH = 3.2;
const LIFTS = 6;
/** Crater wisps and star cores drawn at once. */
const GLEAMS = 96;
const CORES = 8;
/** The carried core: how far below the view's middle it is held, in radians, how far out, its radius and its glow. */
const CARRIED = { below: 0.36, out: 1.5, radius: 0.09, glow: 4 };
/**
 * The trail of wisps to a fallen star, from the nearest monument over the land. Its path swings
 * aside of the straight line by `swing` of its length in two octaves, `cycles` swings of each
 * along it, closing on both ends; every `step` cells it leans towards the lowest land up to
 * `lean` cells aside, a cell aside costing `cost` cells of height. Its height over the land swells
 * from `low` cells in long arcs, one a `swells` cells of its length and at most `most`, each
 * `high` cells up at its crest and climbing over `climb` cells, kept clear of its first `clear[0]`
 * and last `clear[1]` cells; they crest where the land is low against what lies `view` cells
 * ahead, and over water. Its wisps lie `gaps` apart, now and then in loose clusters or past longer
 * gaps, `jitter` cells about its height and drifting `drift` cells about; each is as big as `size` of its distance from the eye, glowing `day` by
 * day and `night` by night. It lights up out from the monument at `run` cells a second, each
 * wisp flaring over `pops` seconds as it does; a wave of light runs along it towards the crater
 * at `wave` a second, `ripple` a cell along it; and it fades over `fades` seconds once the core
 * is lifted. Flying within `reach` cells of a lit wisp, across and up or down, rides it: flight `rides[n]` cells a second
 * faster for the `n`th wisp in a row, a push along the trail, and the wisp bursting, back in
 * `back` seconds. A ride ends once it has faded, so the next wisp must come before then.
 */
const TRAIL_WISPS = {
  swing: [0.09, 0.04],
  cycles: [[1, 1.6], [3, 5]],
  step: 120,
  lean: [40, 80, 120],
  cost: 0.25,
  gaps: [80, 250],
  cluster: { chance: 0.15, count: [2, 4], gaps: [14, 32] },
  long: { chance: 0.08, gaps: [320, 420] },
  low: 10,
  swells: 2800,
  most: 4,
  high: [250, 400],
  climb: [700, 1200],
  clear: [500, 1500],
  view: 1500,
  jitter: [-2, 14],
  drift: [4, 2.5],
  size: 0.0042,
  day: 12,
  night: 3.5,
  run: 1500,
  pops: 0.4,
  wave: 2.2,
  ripple: 0.003,
  fades: 1.5,
  reach: [16, 60],
  rides: [80, 130, 180, 230, 280, 330],
  back: 8,
} as const;
const TRAILS = 160;
/**
 * A trail's wisp hangs at least `over` cells above the highest cell on the way to the wisps either
 * side of it, trees and all, sampled every `every` cells, so riding from one to the next never
 * clips a crown. Within `near` cells of the eye it reads the volume where it holds the way, and
 * elsewhere the levels' land with the tallest tree on any wooded column; it rises at once and
 * sinks to a lower reading by `sinks` of the way a second.
 */
const CANOPY_CLEAR = { over: 6, every: 4, near: 400, sinks: 1.5 } as const;
/**
 * A crater's dressing, laid once the eye comes within `near` cells: a coat of black glass on its
 * walls from `rim` cells out, a ring of molten light along its lip, found as far as `lip` cells out
 * at `RING_POINTS` points round it, and embers spat up off its lava, `embers` a second within
 * `spits` cells of the eye.
 */
const DRESS = { near: 700, rim: [33, 47], lip: [28, 80], embers: 40, spits: 2500 } as const;
const RING_POINTS = 32;
/** How far a crater's floor lies under where its star struck. */
const DEEP = 21;
/**
 * A strike's light in the sky over the land between: it rises over `rise` seconds to `peak` and
 * fades over `fades`, centred `lift` over the horizon towards the strike.
 */
const STRIKE = { rise: 0.12, peak: 0.45, fades: 1.8, lift: 0.03 };

const WARM = [1, 0.72, 0.36] as const;
const STARRY = [1, 0.9, 0.65] as const;
const WHITE = [1, 0.9, 0.7] as const;
const DIM = [0.55, 0.7, 1] as const;
const WISPY = [0.75, 0.95, 1] as const;
/** The ribbons' light: a link touching nothing the light reaches, one it will reach, one it ran along, and one just grown. */
const COLD_LINK = [0.45, 0.58, 0.95] as const;
const JOINED = [1.4, 0.85, 0.32] as const;
const ROUTE = [2.4, 1.45, 0.5] as const;
const FRESH = [2.6, 2.2, 1.6] as const;
/** The search: the run behind a light, the comet at its head, and a light guttering out. */
const TRAIL = [1.5, 0.9, 0.3] as const;
const HOT = [3.2, 2.6, 1.6] as const;
const EMBER = [1, 0.35, 0.1] as const;
const RED = [1, 0.22, 0.1] as const;
/** A falling star's streak and its head. */
const STREAK_LIGHT = [1.6, 1.35, 1.05] as const;
const STREAK_HOT = [5, 4.3, 3] as const;
/** A sight's lines: in sight, hidden at the stub, beyond reach; and the ghost of a relay the light reaches there or not. */
const SEEN = [0.85, 0.9, 1] as const;
const BLOCKED = [2.4, 0.35, 0.12] as const;
const FAR = [0.6, 0.7, 1] as const;
const GHOST = [1.4, 1, 0.5] as const;
const DARK = [0.6, 0.8, 1.1] as const;
const UNFIT = [0.9, 0.22, 0.1] as const;
/** How dark a rim is against its core: a link at rest or a sight's line, and a lit route. */
const RIM = 0.06;
const ROUTE_RIM = 0.15;
const STREAK = [2, 1.7, 1.15] as const;
/** How far towards the eye the light running over a link is drawn, as a share of its distance, so it lies on top. */
const PULL = 0.003;
/**
 * A lit relay at each step from its source, 1 to `LAST`, brighter and bigger nearer: its lamp's
 * glow and its radius as a share of its distance from the eye, its beacon's height in cells, light
 * and least width in points, and its route link's light as a share of a monument's.
 */
const STEPS = {
  glow: [6, 4, 2.6, 1.7],
  size: [0.0065, 0.0052, 0.0042, 0.0034],
  beacon: [150, 100, 62, 32],
  shine: [1.6, 1.1, 0.7, 0.4],
  width: [6, 4.5, 3.2, 2.2],
  link: [1, 0.6, 0.36, 0.2],
} as const;

/**
 * A link at rest: an opaque ribbon, drawn into depth so the sky drawn after it cannot cover it, with
 * a core of its colour and a rim darkened to `color.w` of it, so the rim shows against bright sky
 * and the core against dark land.
 */
const banded = (fragment: lines.Fragment) => {
  'use gpu';
  const rim = std.smoothstep(0.3, 0.65, std.abs(fragment.across));
  const color = fragment.color.xyz * std.mix(1, fragment.color.w, rim);
  return d.vec4f(color * fragment.coverage, fragment.coverage);
};
/** A dashed line at rest, banded as a link, three cells on and three off. */
const dashing = (fragment: lines.Fragment) => {
  'use gpu';
  const rim = std.smoothstep(0.3, 0.65, std.abs(fragment.across));
  const alpha = fragment.coverage * lines.dash(fragment, 3, 3);
  return d.vec4f(fragment.color.xyz * std.mix(1, fragment.color.w, rim) * alpha, alpha);
};
/** Light running over the links, added onto them, brightest along its middle with a soft edge. */
const glowing = (fragment: lines.Fragment) => {
  'use gpu';
  const core = 1 - fragment.across * fragment.across;
  const alpha = fragment.coverage * (0.3 + 0.7 * core * core);
  return d.vec4f(fragment.color.xyz * alpha, alpha);
};

const Light = instances.define('MonumentLight', {
  host: { glow: d.f32, tint: d.vec3f },
  material: (_point, light) => {
    'use gpu';
    return materials.glow(light.tint, light.glow);
  },
});

type V3 = [number, number, number];

export interface Monument {
  /** The column at the middle of its core. */
  x: number;
  z: number;
  /** The height of its top surface, and of the lowest cell it fills. */
  top: number;
  base: number;
  /** The stars set into it, 1 to 3, which set its reach. */
  stars: number;
}

/** A place the light can reach: a monument, or a relay with the cells it filled. */
interface Node {
  /** Where its light hangs, which its links run between. */
  at: V3;
  range: number;
  monument?: Monument;
  cells?: V3[];
  /** A relay's foot cell, under the middle of its pillar. */
  foot?: V3;
  /** How bright it flares over its glow, falling back to none, and whether the light's last search reached it. */
  flare: number;
  reached: boolean;
  /** Its step from the nearest monument over the links as they stand, 0 for a monument, Infinity where no light reaches. */
  step: number;
  /** The step the last dawn's light gave it, Infinity where it did not reach. */
  lit: number;
  /** When it shows as joined to the light, Infinity while it is not, and whether it does now. */
  warmAt: number;
  warm: boolean;
}

interface Link {
  /** The node it grew from and the one it reached. */
  a: Node;
  b: Node;
  length: number;
  /** When it began to grow, -Infinity for one that stood at once, and whether it has reached `b`. */
  born: number;
  arrived: boolean;
}

/** A light running along a link from `from` towards `to`, from `start` seconds into a search, as far as `reach`. */
interface Pulse {
  link: Link;
  from: Node;
  to: Node;
  start: number;
  reach: number;
  /** When it arrives or dies. */
  ends: number;
  /** Whether it reaches `to` first and lights it on, rather than dying on the way or as it arrives. */
  wins: boolean;
  ended: boolean;
  /** Whether `to` sends light on; a light that wins into a dead end gutters there. */
  leads: boolean;
}

/** A fallen star: its crater's middle, its wisps and its core, lying, carried or set. */
interface Star {
  at: V3;
  wisps: { at: V3; lift: number; caught: boolean }[];
  /** Where the core lies, or undefined once set into a monument. */
  core?: V3;
  /** Whether lava was poured into the crater, once the player came near, and when its heights are read again. */
  poured: boolean;
  readIn: number;
  /** The trail of wisps to it, when it began to light up, and how far it has faded since the core was lifted. */
  trail: Wisp[];
  lit: number;
  faded: number;
  /** Whether its dressing is laid, how far out its lip lies round it where found yet, the ring of light along it, and the embers owed. */
  dressed: boolean;
  lip: number[];
  ring: V3[];
  owed: number;
}

/** A trail's wisp: where it hangs, how far along the trail it lies, how high over the land, and its own phase. */
interface Wisp {
  at: V3;
  along: number;
  hover: number;
  phase: number;
  /** When it was last flown through, or -Infinity. */
  taken: number;
  /** The least height it hangs at, over the trees on the way to its neighbours, once the eye comes near. */
  over?: number;
}

/** A star on its way down: the crater it leaves, where its streak starts, and when it lands and is heard. */
interface Falling {
  star: Star;
  from: V3;
  start: number;
  burst: () => void;
  landed: boolean;
  heard: number;
}

export interface Needs {
  blocks: Blocks;
  player: Player;
  wisps: { readonly found: number };
  effects: Effects;
  day: { hour: number; readonly night: number };
  terrain: Pick<Terrain, 'heightAt' | 'landAt' | 'treeAt'>;
  /** How many cells over its foot the tallest tree reaches. */
  tallest: number;
  /** Puts a kind into a cell as the game does, so a lamp lights. */
  put: (x: number, y: number, z: number, kind: number) => void;
  /** Shapes a big crater at a point, burst by the function it returns. */
  fall: (at: readonly number[]) => () => void;
  /** Lights the sky towards a far light, as the sky's `flare` does. */
  flare: (towards: readonly number[], light: readonly number[]) => void;
  /** Pours cooling lava into a crater, saying whether it could yet. */
  pour: (at: readonly number[]) => boolean;
  tell: (words: string) => void;
  spawn: readonly number[];
  /** The first monument's column, as a staged toy sets it; else the best footing near the spawn. */
  site?: readonly [number, number];
  /** Hears of a star striking the land at a point, as it lands. Default nothing. */
  struck?: (at: readonly number[]) => void;
  /** Whether standing water covers a column, where no hearth stands. Default none but the sea. */
  wet?: (x: number, z: number) => boolean;
  /** Rolls dust out over the ground at the foot of what stands up, as `rising` asks. Default none. */
  dust?: (at: readonly number[], radius: number, kind: number, count: number) => void;
}

/** Where the view would set a monument or a relay: its middle column, the ground under each cell of its footprint, and whether it may stand there, or why not. */
interface Site {
  x: number;
  z: number;
  y: number;
  half: number;
  grounds: number[];
  ok: boolean;
  why: string;
  /** The monument aimed at, which a star goes into. */
  into?: Monument;
}

/** A hearth the dawn light runs to: where its stone stands, whether a dawn has lit it, and what hears of each dawn that reaches it. */
interface Hearth {
  at: V3;
  lit: boolean;
  flare: number;
  reached?: (first: boolean) => void;
}

/** The light running down from the node that shines on a hearth to it, from `start` seconds into a search. */
interface Kindling {
  hearth: Hearth;
  from: Node;
  start: number;
  length: number;
  ends: number;
  ended: boolean;
}

/** The world's seed, as a whole number for the stars' falls. */
const SEEDED = (Math.imul(Math.round(SEED.x), 73856093) ^ Math.imul(Math.round(SEED.y), 19349663)) >>> 0;

/** Creates the toy: its first monument stands once the land round the spawn is known. */
export function create(root: TgpuRoot, { blocks, player, wisps, effects, day, terrain, tallest, put, fall, flare, pour, tell, spawn, site: placed, struck, wet, dust }: Needs) {
  const core = meshes.icosphere({ radius: 1, segments: 1 });
  const round = meshes.icosphere({ radius: 1, segments: 3 });
  const pool = meshPool.create(root, meshPool.roomFor([core, round]));
  const ball = pool.add(core);
  const smooth = pool.add(round);
  const set = instances.create(root, pool, { kind: Light, capacity: MONUMENTS + RELAYS + BALLS + GLEAMS + CORES + TRAILS + GLIMMERS + HEARTHS });
  const lights = Array.from({ length: MONUMENTS + RELAYS }, () => set.add(ball, { scale: 0 }));
  const balls = Array.from({ length: BALLS }, () => set.add(ball, { scale: 0 }));
  const gleams = Array.from({ length: GLEAMS }, () => set.add(ball, { scale: 0 }));
  const cores = Array.from({ length: CORES }, () => set.add(smooth, { scale: 0 }));
  const trails = Array.from({ length: TRAILS }, () => set.add(ball, { scale: 0 }));
  const glimmers = Array.from({ length: GLIMMERS }, () => set.add(ball, { scale: 0 }));
  const fires = Array.from({ length: HEARTHS }, () => set.add(ball, { scale: 0 }));
  const ribbons = lines.create(root, { capacity: RIBBONS, length: BENDS, units: 'points', blend: 'opaque', shade: banded, label: 'light links' });
  const glows = lines.create(root, { capacity: GLOWS, length: BENDS, units: 'points', blend: 'add', shade: glowing, label: 'light runs' });
  const dashes = lines.create(root, { capacity: DASHES, length: 2, units: 'points', blend: 'opaque', shade: dashing, startCap: lines.caps.butt, endCap: lines.caps.butt, label: 'light reach' });
  const outlines = lines.create(root, { capacity: GHOSTS, length: 2, units: 'points', blend: 'opaque', shade: banded, label: 'light ghost' });
  const rising = risingOf.create(root, { blocks, dust, ground: (x, z) => Math.round(landOf(x, z)) });
  const positions = new Float32Array(BENDS * 3);
  const widths = new Float32Array(BENDS);
  const tint = new Float32Array(4);
  const tints = new Float32Array(BENDS * 4);

  /** The land's height at a column: the volume's ground where it holds the column, else the levels'. */
  const groundOf = (x: number, z: number) => {
    const [cx, cz] = [Math.floor(x), Math.floor(z)];
    return blocks.holds(cx, cz) ? blocks.ground(cx, cz) : terrain.heightAt(x, z);
  };
  const landOf = (x: number, z: number) => groundOf(x, z) ?? 0;
  /** The bare land's height at a column, under any tree standing there where the volume holds it. */
  const soilOf = (x: number, z: number) => {
    const [cx, cz] = [Math.floor(x), Math.floor(z)];
    if (!blocks.holds(cx, cz)) return landOf(x, z);
    let y = blocks.ground(cx, cz);
    while (y > 0 && woody(blocks.get(cx, y - 1, cz))) y--;
    return y;
  };
  const rings = ringsOf(root, landOf);

  const monuments: Monument[] = [];
  const nodes: Node[] = [];
  let links: Link[] = [];
  /** The links the last dawn's light ran along, which carry a glider and lift it over their relays. */
  let route = new Set<Link>();
  /** What a relay set at `from` would see, and the step it would light at. */
  let sight: { foot: V3; from: V3; seen: { to: V3; clear: boolean }[]; far: V3[]; fits: boolean; step: number; site?: Site } | undefined;
  /** Where the carried star would go now, and the ghost drawn last, by what it showed. */
  let starSite: Site | undefined;
  let outlined = '';
  /** Whether a monument or a relay is standing up now, which counts against the toy's most. */
  let standing: 'monument' | 'relay' | undefined;
  let sighting = false;
  let sighted = 0;
  /** The relay E would take back now, if any. */
  let aimed: Node | undefined;
  /** The search under way: its lights, how far into it, and the links its light has run along. */
  let search: { time: number; pulses: Pulse[]; kindlings: Kindling[]; ends: number; lit: Set<Link> } | undefined;
  const hearths: Hearth[] = [];
  /**
   * Whether the glimmer shows, how far it has faded in, how many motes it drew, and the ground it
   * read: the height of each grid column's mote, NaN where no hearth may be staked, for the network
   * as it stood at `era`.
   */
  let staking = false;
  let glimmered = 0;
  let glimmering = 0;
  let era = 0;
  let readAt = -1;
  const stakeable = new Map<number, number>();
  /** The ride under way: the link's nodes it runs from and towards, its speed, and how long it has been held back. */
  let ride: { from: Node; to: Node; speed: number; stuck: number; along: number } | undefined;
  /** Whether the glider let go or coasted out and has not yet left every stream, which keeps them from catching it. */
  let loose = false;
  /** When the glider was last carried or checked for a stream; a glide that starts later starts afresh. */
  let checked = -Infinity;
  let hour = day.hour;
  let time = 0;
  let given = 0;
  /** The first monument's stamp, waiting to be laid with the player held on its top. */
  let raising: { top: V3; laid: boolean } | undefined;
  let sited = false;
  /** The stars that fell, the one falling, the one carried, the nights begun and the hour tonight's falls. */
  const stars: Star[] = [];
  let falling: Falling | undefined;
  let carrying: Star | undefined;
  let nights = 0;
  let due: number | undefined;
  /** Whether a star was called before tonight's dusk, which then sends none of its own. */
  let called = false;
  /** Whether a called dawn skipped a night's star, which then falls on the next night. */
  let owed = false;
  let skipping = false;
  let fell = 0;
  /** The keys used once, after which their prompts no longer show. */
  const used = { sight: false, place: false, take: false, dawn: false, star: false };
  const audio = thumper();

  const relays = () => nodes.filter((node) => node.cells);
  const carried = () => START + given + wisps.found - relays().length - (standing === 'relay' ? 1 : 0);
  const apart = (a: readonly number[], b: readonly number[]) => Math.hypot(b[0]! - a[0]!, b[1]! - a[1]!, b[2]! - a[2]!);
  const toward = (a: readonly number[], b: readonly number[], t: number): V3 => [a[0]! + (b[0]! - a[0]!) * t, a[1]! + (b[1]! - a[1]!) * t, a[2]! + (b[2]! - a[2]!) * t];
  const other = (one: Link, node: Node) => (one.a === node ? one.b : one.b === node ? one.a : undefined);
  const reachOf = (a: Node | number, b: Node) => Math.min(typeof a === 'number' ? a : a.range, b.range);
  const linkOf = (a: Node, b: Node) => links.find((one) => (one.a === a && one.b === b) || (one.a === b && one.b === a));
  /** Whether a node sends the light on: a monument, or a relay short of the last step. */
  const passes = (node: Node) => node.monument !== undefined || node.step < LAST;
  /** Whether a link carries a glider: the last dawn's light, or this one's, ran along it. */
  const rideable = (one: Link) => route.has(one) || (search?.lit.has(one) ?? false);
  /** A point `RIDE.over` above a node's light, where its streams meet. */
  const over = (node: Node): V3 => [node.at[0], node.at[1] + RIDE.over, node.at[2]];
  const unit = (v: readonly number[]) => {
    const length = Math.hypot(v[0]!, v[1]!, v[2]!) || 1;
    return v.map((x) => x / length) as V3;
  };
  const dot = (a: readonly number[], b: readonly number[]) => a[0]! * b[0]! + a[1]! * b[1]! + a[2]! * b[2]!;
  const minus = (a: readonly number[], b: readonly number[]): V3 => [a[0]! - b[0]!, a[1]! - b[1]!, a[2]! - b[2]!];
  /**
   * How near a point came to an eye moving from `from` to `to` this frame, heights counting
   * `squash` as much; from `to` alone when `from` is unknown.
   */
  const passing = (from: readonly number[], to: readonly number[], point: readonly number[], squash: number) => {
    const [mx, my, mz] = [to[0]! - from[0]!, to[1]! - from[1]!, to[2]! - from[2]!];
    const moved = mx * mx + my * my + mz * mz;
    const t = moved > 0 ? Math.max(0, Math.min(1, ((point[0]! - from[0]!) * mx + (point[1]! - from[1]!) * my + (point[2]! - from[2]!) * mz) / moved)) : 1;
    return Math.hypot(from[0]! + mx * t - point[0]!, (from[1]! + my * t - point[1]!) * squash, from[2]! + mz * t - point[2]!);
  };

  /** The first monument: on the best footing `NEAR` cells from the spawn, once the volume holds it. */
  function site() {
    const [sx, sz] = [Math.floor(spawn[0]!), Math.floor(spawn[2]!)];
    if (!blocks.ready || terrain.landAt(sx, sz) === undefined) return;
    const half = (BOX - 1) / 2;
    let best = { x: sx, z: sz, low: -Infinity };
    if (placed) {
      if (!blocks.holds(placed[0], placed[1])) return;
      best = { x: placed[0], z: placed[1], low: Infinity };
      for (let z = -4; z <= 4; z++) for (let x = -4; x <= 4; x++) best.low = Math.min(best.low, terrain.landAt(placed[0] + x, placed[1] + z) ?? Infinity);
    }
    for (let dz = -NEAR[1]; dz <= NEAR[1] && !placed; dz += 4) {
      for (let dx = -NEAR[1]; dx <= NEAR[1]; dx += 4) {
        const out = Math.hypot(dx, dz);
        if (out < NEAR[0] || out > NEAR[1]) continue;
        let low = Infinity;
        for (let z = -4; z <= 4 && low > best.low; z++) for (let x = -4; x <= 4; x++) low = Math.min(low, terrain.landAt(sx + dx + x, sz + dz + z) ?? -Infinity);
        if (low > best.low) best = { x: sx + dx, z: sz + dz, low };
      }
    }
    if (best.low === -Infinity) return;
    sited = true;
    const ring = (lx: number, lz: number) => terrain.landAt(best.x + lx - half, best.z + lz - half) ?? best.low;
    raise(best.x, best.z, ring, TALL.first);
    raising = { top: [best.x + 0.5, monuments[0]!.top, best.z + 0.5], laid: false };
  }

  /**
   * Raises a monument with one star at a column, `tall` over the highest ground under its core,
   * its base under the lowest of its box; `ring` gives the ground at a cell of the 11 by 11 box.
   * Its links grow out once it stands.
   */
  function raise(x: number, z: number, ring: (lx: number, lz: number) => number, tall: number) {
    const { monument, shape } = plan(x, z, ring, tall);
    const node = stand(monument);
    blocks.stamp([shape], () => {
      if (raising) raising.laid = true;
      stood(node);
    });
    return monument;
  }

  /** A monument with one star at a column, `tall` over the highest ground under its core and its base under the lowest of its box, and its stamp. */
  function plan(x: number, z: number, ring: (lx: number, lz: number) => number, tall: number) {
    const inset = (BOX - CORE) / 2;
    let [high, low] = [-Infinity, Infinity];
    for (let lz = 0; lz < BOX; lz++) {
      for (let lx = 0; lx < BOX; lx++) {
        const h = ring(lx, lz);
        low = Math.min(low, h);
        if (lx >= inset && lx < BOX - inset && lz >= inset && lz < BOX - inset) high = Math.max(high, h);
      }
    }
    const monument: Monument = { x, z, top: high + tall, base: low - 6, stars: 1 };
    return { monument, shape: shapeOf(x, z, monument.base, monument.top, ring) };
  }

  /** A monument joins the toy: its light, before its links grow. */
  function stand(monument: Monument) {
    const { x, z } = monument;
    monuments.push(monument);
    const node: Node = {
      at: [x + 0.5, monument.top + BEACON, z + 0.5],
      range: RANGE.monument[0],
      monument,
      flare: 1,
      reached: false,
      step: 0,
      lit: 0,
      warmAt: -Infinity,
      warm: true,
    };
    nodes.push(node);
    return node;
  }

  /** A monument stands: its beacon lights, its ring spreads and its links grow out. */
  function stood(node: Node) {
    const { monument } = node;
    node.flare = 1;
    warmFrom(node, link(node, time + RISE));
    rings.start([monument!.x + 0.5, monument!.top, monument!.z + 0.5]);
    effects.burst(node.at, { count: 600, scatter: 50, color: [7, 4.5, 1.8, 1], size: 1, life: 2.6 });
  }

  /** The cells a stamp marks, each with its kind. */
  function cellsOf(shape: Shape) {
    const [sx, sy, sz] = shape.size;
    const cells: { at: V3; kind: number }[] = [];
    for (let ly = 0; ly < sy; ly++) {
      for (let lz = 0; lz < sz; lz++) {
        for (let lx = 0; lx < sx; lx++) {
          const bit = lx + sx * (lz + sz * ly);
          if (shape.bits[bit >> 5]! & (1 << (bit & 31))) cells.push({ at: [shape.min[0] + lx, shape.min[1] + ly, shape.min[2] + lz], kind: shape.kind });
        }
      }
    }
    return cells;
  }

  /** Where the view meets the land or a block within `AIM` cells. */
  function aimedCell(): V3 | undefined {
    const eye = player.eye;
    const ray = facing(player.yaw, player.pitch);
    for (let t = 0.5; t <= AIM; t += 0.25) {
      const [x, y, z] = [eye[0] + ray[0] * t, eye[1] + ray[1] * t, eye[2] + ray[2] * t];
      const [cx, cy, cz] = [Math.floor(x), Math.floor(y), Math.floor(z)];
      if (blocks.holds(cx, cz) ? blocks.solid(cx, cy, cz) : y <= landOf(x, z)) return [cx, cy, cz];
    }
    return undefined;
  }

  /** Where the view would set a monument, `big`, or a relay, and whether it may stand there, or why not; none where the view meets no land. */
  function siteFor(big: boolean): Site | undefined {
    const hit = aimedCell();
    if (!hit) return undefined;
    const [x, hy, z] = hit;
    const half = big ? (BOX - 1) / 2 : 1;
    if (big) {
      const into = monuments.find((one) => Math.abs(x - one.x) <= half && Math.abs(z - one.z) <= half && hy >= one.base && hy <= one.top + 1);
      if (into) return { x: into.x, z: into.z, y: into.top, half, grounds: [], ok: into.stars < RANGE.monument.length, why: into.stars < RANGE.monument.length ? '' : 'This monument holds three stars', into };
    }
    const grounds: number[] = [];
    let [far, soaked, wooded] = [false, false, false];
    for (let dz = -half; dz <= half; dz++) {
      for (let dx = -half; dx <= half; dx++) {
        const [cx, cz] = [x + dx, z + dz];
        if (!blocks.holds(cx, cz)) {
          far = true;
          grounds.push(Math.round(landOf(cx, cz)));
          continue;
        }
        const soil = soilOf(cx, cz);
        if (blocks.ground(cx, cz) !== soil) wooded = true;
        if (soil <= SEA || wet?.(cx, cz)) soaked = true;
        grounds.push(soil);
      }
    }
    const y = grounds[grounds.length >> 1]!;
    const spread = Math.max(...grounds) - Math.min(...grounds);
    const [px, py, pz] = player.position;
    const near = monuments.some((one) => Math.max(Math.abs(x - one.x), Math.abs(z - one.z)) <= half + (BOX - 1) / 2 + CLEAR) || relays().some(({ foot }) => Math.max(Math.abs(x - foot![0]), Math.abs(z - foot![2])) <= half + 1 + CLEAR);
    const inside = Math.abs(px! - x - 0.5) < half + 1 && Math.abs(pz! - z - 0.5) < half + 1 && py! < y + (big ? TALL.raised + 10 : STONE + 2);
    const why = far
      ? 'Too far to read the ground'
      : soaked
        ? 'Not in water'
        : wooded
          ? 'A tree stands in the way'
          : spread > (big ? UNEVEN.monument : UNEVEN.relay)
            ? 'The ground is too uneven'
            : near
              ? 'Too near another stone'
              : inside
                ? 'Stand clear of it'
                : rising.busy
                  ? 'Wait for the last to stand'
                  : big && monuments.length >= MONUMENTS
                    ? 'No more monuments in this toy'
                    : !big && search
                      ? 'Wait for the light to pass'
                      : !big && carried() < 1
                        ? 'No wisps left'
                        : !big && relays().length >= RELAYS
                          ? 'No more relays'
                          : '';
    return { x, z, y, half, grounds, ok: why === '', why };
  }

  /** Draws a site's ghost: each cell of its footprint outlined on its ground, its edge bolder; or the top of the monument a star goes into. */
  function outline(site: Site | undefined) {
    const key = site ? `${site.x},${site.z},${site.ok},${site.into ? 1 : 0},${site.grounds.join(',')}` : '';
    if (key === outlined) return;
    outlined = key;
    let n = 0;
    const color = site?.ok ? GHOST : UNFIT;
    const segment = (from: readonly number[], to: readonly number[], width: number) => {
      if (n >= GHOSTS) return;
      tint.set([color[0], color[1], color[2], RIM]);
      outlines.write(n++, [...from, ...to], { width, color: tint });
    };
    if (site?.into) {
      const { x, z, top } = site.into;
      const [x0, x1, z0, z1, y] = [x - site.half, x + site.half + 1, z - site.half, z + site.half + 1, top + 0.05];
      segment([x0, y, z0], [x1, y, z0], EDGE);
      segment([x1, y, z0], [x1, y, z1], EDGE);
      segment([x1, y, z1], [x0, y, z1], EDGE);
      segment([x0, y, z1], [x0, y, z0], EDGE);
    } else if (site) {
      const { x, z, half, grounds } = site;
      const side = half * 2 + 1;
      grounds.forEach((ground, n) => {
        const [cx, cz] = [x - half + (n % side), z - half + Math.floor(n / side)];
        const y = ground + 0.05;
        const [lx, lz] = [n % side, Math.floor(n / side)];
        segment([cx, y, cz], [cx + 1, y, cz], lz === 0 ? EDGE : CELL);
        segment([cx + 1, y, cz], [cx + 1, y, cz + 1], lx === side - 1 ? EDGE : CELL);
        segment([cx + 1, y, cz + 1], [cx, y, cz + 1], lz === side - 1 ? EDGE : CELL);
        segment([cx, y, cz + 1], [cx, y, cz], lx === 0 ? EDGE : CELL);
      });
    }
    outlines.shown = n;
  }

  /** Stands a monument up at a site, its links growing out once it stands. */
  function standMonument(site: Site) {
    const { x, z, grounds } = site;
    const { monument, shape } = plan(x, z, (lx, lz) => grounds[lx + BOX * lz]!, TALL.raised);
    standing = 'monument';
    return rising.start(
      {
        x,
        z,
        half: (BOX - 1) / 2,
        pit: (CORE - 1) / 2,
        big: true,
        cells: cellsOf(shape),
        crown: [x + 0.5, monument.top + 0.6, z + 0.5],
        lay: (rubble, laid) => blocks.stamp([shape, ...risingOf.shapesOf(rubble)], () => laid()),
        stood: () => {
          standing = undefined;
          stood(stand(monument));
        },
      },
    );
  }

  /** The stream a glider at `position` falls into, heading the way it moves, or the way it looks when it moves across. */
  function caught(position: readonly number[], velocity: readonly number[], view: readonly number[]) {
    let best: { from: Node; to: Node; off: number; along: number } | undefined;
    for (const one of links) {
      if (!rideable(one)) continue;
      const [a, b] = [over(one.a), over(one.b)];
      const u = unit(minus(b, a));
      const length = apart(a, b);
      const s = dot(minus(position, a), u);
      if (s < 0 || s > length) continue;
      const off = apart(position, toward(a, b, s / length));
      if (off > RIDE.radius || (best && off > best.off)) continue;
      const moving = dot(velocity, u);
      const forward = Math.abs(moving) > 0.25 * Math.hypot(velocity[0]!, velocity[1]!, velocity[2]!) ? moving > 0 : dot(view, u) >= 0;
      best = forward ? { from: one.a, to: one.b, off, along: s } : { from: one.b, to: one.a, off, along: length - s };
    }
    if (loose) {
      loose = best !== undefined;
      return undefined;
    }
    return best && { from: best.from, to: best.to, speed: Math.max(12, Math.abs(dot(velocity, unit(minus(over(best.to), over(best.from)))))), stuck: 0, along: best.along };
  }

  /**
   * Carries a glider one step along the ride, catching it first if it falls into a stream: it is
   * drawn to the line and sped along it, takes the link nearest its view at a node, and lets go on
   * a tap of Space, keeping its speed, or when the link goes or the land holds it back.
   */
  function carry(position: readonly number[], velocity: number[], view: readonly number[], dt: number, tapped: boolean) {
    if (time - checked > 0.1) [ride, loose] = [undefined, false];
    checked = time;
    if (ride && (tapped || !linkOf(ride.from, ride.to))) {
      loose = true;
      ride = undefined;
      return tapped ? ('released' as const) : undefined;
    }
    if (!ride) {
      ride = caught(position, velocity, view);
      if (!ride) return undefined;
    }
    let [a, b] = [over(ride.from), over(ride.to)];
    let u = unit(minus(b, a));
    let length = apart(a, b);
    let s = dot(minus(position, a), u);
    // At either end the stream hands the glider to the lit link nearest its view, or lets it coast out
    if ((s >= length && ride.speed > 0) || (s <= 0 && ride.speed < 0)) {
      const node = ride.speed > 0 ? ride.to : ride.from;
      const behind = ride.speed > 0 ? ride.from : ride.to;
      let next: { far: Node; score: number } | undefined;
      for (const one of links) {
        const far = other(one, node);
        if (!far || far === behind || !rideable(one)) continue;
        const score = dot(unit(minus(far.at, node.at)), view);
        if (score >= RIDE.cone && (!next || score > next.score)) next = { far, score };
      }
      const heading = ride.speed > 0 ? u : (u.map((v) => -v) as V3);
      if (!next) {
        for (let axis = 0; axis < 3; axis++) velocity[axis] = heading[axis]! * Math.abs(ride.speed);
        loose = true;
        ride = undefined;
        return undefined;
      }
      // A glider backing up under S keeps backing up: the link runs towards the node it came along
      ride = ride.speed > 0 ? { from: node, to: next.far, speed: ride.speed, stuck: 0, along: 0 } : { from: next.far, to: node, speed: ride.speed, stuck: 0, along: 0 };
      [a, b] = [over(ride.from), over(ride.to)];
      u = unit(minus(b, a));
      length = apart(a, b);
      s = dot(minus(position, a), u);
    }
    const braking = player.keys.has('KeyS');
    // A glider that backed up under S carries on the way it now goes once S is let go
    if (!braking && ride.speed < 0) {
      ride = { from: ride.to, to: ride.from, speed: -ride.speed, stuck: 0, along: length - s };
      [a, b] = [b, a];
      u = u.map((v) => -v) as V3;
      s = length - s;
    }
    const target = braking ? -0.5 * RIDE.top : RIDE.top;
    ride.speed += Math.max(-RIDE.brakes * dt, Math.min(RIDE.speeds * dt, target - ride.speed));
    // Held back by the land: the glider moved much less along the line than it was carried
    ride.stuck = Math.abs(s - ride.along) < Math.abs(ride.speed) * dt * 0.25 && Math.abs(ride.speed) > 8 ? ride.stuck + dt : 0;
    ride.along = s;
    if (ride.stuck > 0.4) {
      loose = true;
      ride = undefined;
      return undefined;
    }
    const closest = toward(a, b, Math.max(0, Math.min(length, s)) / length);
    const off = minus(closest, position);
    const reach = Math.min(1, 30 / Math.max(1e-3, Math.hypot(...off) * RIDE.pull));
    for (let axis = 0; axis < 3; axis++) velocity[axis] = u[axis]! * ride.speed + off[axis]! * RIDE.pull * reach;
    return 'carried' as const;
  }

  /** Where the land first stands over the line from `from` to `to`, or undefined when it is clear; `skip` cells off each end are the nodes' own. */
  function blocking(from: readonly number[], to: readonly number[], skip: [number, number]) {
    const length = Math.hypot(to[0]! - from[0]!, to[2]! - from[2]!);
    // Long lines read the land every two cells, as coarsely as the far maps hold it
    const stride = length > 600 ? 2 : 1;
    for (let along = skip[0]; along < length - skip[1]; along += stride) {
      const [x, y, z] = toward(from, to, along / length);
      if (landOf(x, z) > y + GRAZE) return [x, y, z] as V3;
    }
    return undefined;
  }
  const skipOf = (node: Node) => (node.monument ? 8 : 3);

  /** Links a node to every node in range of both and in sight, the new links growing from it from `born` seconds on, `STAGGER` apart. */
  function link(node: Node, born = -Infinity) {
    links = links.filter((one) => one.a !== node && one.b !== node);
    const made: Link[] = [];
    for (const far of nodes) {
      if (far === node) continue;
      const length = apart(node.at, far.at);
      if (length > reachOf(node, far)) continue;
      if (!blocking(node.at, far.at, [skipOf(node), skipOf(far)])) made.push({ a: node, b: far, length, born, arrived: born === -Infinity });
    }
    // The lit network first, so the payoff comes with the first link, then the nearest
    made.sort((p, q) => Number(q.b.warm) - Number(p.b.warm) || p.length - q.length);
    made.forEach((one, n) => (one.born = born + n * STAGGER));
    links.push(...made);
    restep();
    return made;
  }

  /** Each node's step from the nearest monument over the links as they stand: the light passes on from each node short of the last. */
  function restep() {
    era++;
    for (const node of nodes) node.step = node.monument ? 0 : Infinity;
    const open = nodes.filter((node) => node.monument);
    while (open.length) {
      const node = open.shift()!;
      if (!passes(node)) continue;
      for (const one of links) {
        const far = other(one, node);
        if (far && far.step > node.step + 1) {
          far.step = node.step + 1;
          open.push(far);
        }
      }
    }
  }
  const joined = (node: Node) => node.step < Infinity;

  /** Warms the nodes the light reaches at once and cools the rest. */
  function rewarm() {
    for (const node of nodes) {
      if (!joined(node)) node.warmAt = Infinity;
      else if (node.warmAt === Infinity) node.warmAt = time;
    }
  }

  /**
   * After a node stands: it warms as its first link to the light arrives, and the nodes it newly
   * joins to the light warm after it, out along the links as fast as `WAVE`.
   */
  function warmFrom(node: Node, made: Link[]) {
    rewarm();
    if (!joined(node)) return;
    for (const one of made) if (one.b.warmAt < Infinity) node.warmAt = Math.min(node.warmAt, Math.max(one.b.warmAt, one.born + GROW));
    const open = [node];
    while (open.length) {
      const from = open.shift()!;
      for (const one of links) {
        const far = other(one, from);
        if (!far || !joined(far) || far.monument) continue;
        const at = Math.max(from.warmAt + one.length / WAVE, one.born + GROW);
        if (at < far.warmAt) {
          far.warmAt = at;
          open.push(far);
        }
      }
    }
  }

  /** The relay the player stands on, or the one they look at within `TAKES` cells, roughly. */
  function aiming() {
    const [px, py, pz] = player.position as unknown as V3;
    const eye = player.eye;
    const ray = facing(player.yaw, player.pitch);
    let best: { node: Node; t: number } | undefined;
    for (const node of relays()) {
      const [fx, fy, fz] = node.foot!;
      if (Math.abs(px - fx - 0.5) < 1.8 && Math.abs(pz - fz - 0.5) < 1.8 && py >= fy + STONE && py < fy + STONE + 3) return node;
      // The nearest approach of the view to the relay's upright, a cell and a half wide and wider far off
      const [cx, cz] = [fx + 0.5 - eye[0], fz + 0.5 - eye[2]];
      const flat = Math.hypot(ray[0], ray[2]);
      const t = flat > 1e-4 ? (cx * ray[0] + cz * ray[2]) / (flat * flat) : 0;
      if (t <= 0 || t > TAKES) continue;
      const y = Math.min(fy + RELAY_EYE, Math.max(fy, eye[1] + ray[1] * t));
      const off = Math.hypot(eye[0] + ray[0] * t - fx - 0.5, eye[1] + ray[1] * t - y, eye[2] + ray[2] * t - fz - 0.5);
      if (off < 1.6 + t * 0.03 && (!best || t < best.t)) best = { node, t };
    }
    return best?.node;
  }

  /** Reads the land from where the player stands, or from the ground under them in the air, as a relay set there would. */
  function look() {
    const site = siteFor(false);
    if (!site) {
      sight = undefined;
      return;
    }
    const { x, y, z } = site;
    const from: V3 = [x + 0.5, y + RELAY_EYE, z + 0.5];
    const seen: { to: V3; clear: boolean }[] = [];
    const far: V3[] = [];
    let step = Infinity;
    for (const node of nodes) {
      const away = apart(from, node.at);
      const reach = reachOf(RANGE.relay, node);
      if (away < 4 || away > reach * 2) continue;
      if (away > reach) {
        far.push(toward(from, node.at, reach / away));
        continue;
      }
      const hidden = blocking(from, node.at, [3, skipOf(node)]);
      seen.push({ to: hidden ?? node.at, clear: !hidden });
      if (!hidden && passes(node)) step = Math.min(step, node.step + 1);
    }
    sight = { foot: [x, y, z], from, seen, far, fits: site.ok && !aimed, step, site };
  }

  /** Sets the light out from every monument through the network, every link at once, and plans its run. */
  function dawn() {
    for (const node of nodes) link(node);
    rewarm();
    for (const node of nodes) node.reached = false;
    // Each node is reached first along its quickest path from a monument; a light from every node
    // it reaches that passes it on runs out along each of its other links
    const sources = nodes.filter((node) => node.monument);
    const reached = new Map<Node, { at: number; by?: Node }>(sources.map((node) => [node, { at: 0 }]));
    const open = [...sources];
    while (open.length) {
      open.sort((a, b) => reached.get(a)!.at - reached.get(b)!.at);
      const node = open.shift()!;
      if (!passes(node)) continue;
      const { at } = reached.get(node)!;
      for (const one of links) {
        const far = other(one, node);
        if (!far) continue;
        const arrives = at + one.length / PULSE;
        const known = reached.get(far);
        if (known && known.at <= arrives) continue;
        reached.set(far, { at: arrives, by: node });
        if (!open.includes(far)) open.push(far);
      }
    }
    const pulses: Pulse[] = [];
    for (const [node, { at, by }] of reached) {
      for (const one of links) {
        const far = other(one, node);
        if (!far || far === by) continue;
        if (!passes(node)) {
          // The last relay lights but passes nothing on: a little light runs out and dies
          const reach = Math.min(one.length * DRY.share, DRY.most);
          pulses.push({ link: one, from: node, to: far, start: at, reach, ends: at + reach / PULSE, wins: false, ended: false, leads: false });
          continue;
        }
        const back = reached.get(far)!;
        const wins = back.by === node;
        // Two lights running at each other along a link die where they meet
        const meets = wins ? one.length : (one.length + (back.at - at) * PULSE) / 2;
        const reach = Math.max(0, Math.min(one.length, meets));
        pulses.push({ link: one, from: node, to: far, start: at, reach, ends: at + reach / PULSE, wins, ended: false, leads: false });
      }
    }
    for (const pulse of pulses) pulse.leads = pulse.to.monument !== undefined || pulses.some((next) => next.from === pulse.to);
    // Each hearth the light shines on is lit from the node whose light comes to it first
    const kindlings: Kindling[] = [];
    for (const hearth of hearths) {
      const to = hearthLight(hearth);
      let first: Kindling | undefined;
      for (const [node, { at }] of reached) {
        if (!shinesOn(node, to)) continue;
        const length = apart(node.at, to);
        if (!first || at + length / PULSE < first.ends) first = { hearth, from: node, start: at, length, ends: at + length / PULSE, ended: false };
      }
      if (first) kindlings.push(first);
    }
    const ends = Math.max(0, ...pulses.map((pulse) => pulse.ends), ...kindlings.map((one) => one.ends)) + FADES;
    search = { time: 0, pulses, kindlings, ends, lit: new Set() };
    for (const node of sources) {
      node.flare = 1;
      node.reached = true;
      effects.burst(node.at, { count: 300, scatter: 30, color: [6, 4, 1.6, 1], size: 0.7, life: 1.4 });
    }
  }

  /** A light arriving: the node it reaches flares. */
  function arrive(node: Node) {
    node.reached = true;
    node.flare = 1;
    effects.burst(node.at, { count: node.monument ? 160 : 80, scatter: node.monument ? 20 : 10, color: [5, 3.6, 1.6, 1], size: 0.35, life: 0.9 });
  }

  /** Where a hearth's light hangs, over its stone. */
  const hearthLight = (hearth: Hearth): V3 => [hearth.at[0], hearth.at[1] + HEARTH.over, hearth.at[2]];

  /** A light coming down to a hearth: it lights, and hears of the dawn. */
  function kindle(hearth: Hearth) {
    const first = !hearth.lit;
    hearth.lit = true;
    hearth.flare = 1;
    effects.burst(hearthLight(hearth), { count: 160, scatter: 6, color: [6, 3.4, 1.2, 1], size: 0.35, life: 1.2 });
    hearth.reached?.(first);
  }

  /** Whether a node the dawn light reaches shines on a point: within its pool, by its step, and in sight of its light. */
  function shinesOn(node: Node, at: readonly number[]) {
    const pool = SHINES[node.step];
    if (pool === undefined || Math.hypot(at[0]! - node.at[0], at[2]! - node.at[2]) > pool) return false;
    return !blocking(node.at, at, [skipOf(node), 1]);
  }

  /** Whether the dawn light reaches a column's ground through the network as it stands. */
  function reaches(x: number, z: number) {
    const [cx, cz] = [Math.floor(x) + 0.5, Math.floor(z) + 0.5];
    const at = [cx, landOf(cx, cz) + 1.5, cz];
    return nodes.some((node) => shinesOn(node, at));
  }

  /** Whether a hearth could stand on a column: known, dry land over the sea, no tree, and no steeper than a step in three cells. */
  function openAt(x: number, z: number) {
    const land = terrain.landAt(x, z);
    if (land === undefined || land < SEA || terrain.treeAt(x, z) !== false || wet?.(x, z)) return false;
    const y = landOf(x, z);
    return Math.abs(landOf(x + 3, z) - y) <= 1 && Math.abs(landOf(x - 3, z) - y) <= 1 && Math.abs(landOf(x, z + 3) - y) <= 1 && Math.abs(landOf(x, z - 3) - y) <= 1;
  }

  /** The glimmer's grid columns round the eye's, nearest first. */
  const around = (() => {
    const most = Math.ceil(GLIMMER.radius / GLIMMER.spacing);
    const out: [number, number][] = [];
    for (let dz = -most; dz <= most; dz++) {
      for (let dx = -most; dx <= most; dx++) if (Math.hypot(dx, dz) * GLIMMER.spacing <= GLIMMER.radius + GLIMMER.spacing) out.push([dx, dz]);
    }
    return out.sort((a, b) => Math.hypot(...a) - Math.hypot(...b));
  })();
  /** A number in [0, 1) fixed for a grid column and a salt, so each column keeps its mote. */
  const scatter = (gx: number, gz: number, salt: number) => {
    let h = Math.imul(gx, 73856093) ^ Math.imul(gz, 19349663) ^ Math.imul(salt + 1, 83492791) ^ SEEDED;
    h = Math.imul(h ^ (h >>> 16), 0x45d9f3b);
    h = Math.imul(h ^ (h >>> 16), 0x45d9f3b);
    return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
  };

  /** Draws the motes over the ground round the eye where a hearth may be staked, reading more of it while the frame's budget lasts. */
  function drawGlimmer(dt: number, eye: readonly number[]) {
    glimmering = Math.max(0, Math.min(1, glimmering + (staking ? dt : -dt) / GLIMMER.fades));
    let shown = 0;
    if (glimmering > 0) {
      if (readAt !== era || stakeable.size > 60000) {
        stakeable.clear();
        readAt = era;
      }
      const until = performance.now() + GLIMMER.budget;
      const glow = GLIMMER.glow.day + (GLIMMER.glow.night - GLIMMER.glow.day) * day.night;
      const size = GLIMMER.size.day + (GLIMMER.size.night - GLIMMER.size.day) * day.night;
      const sun = Math.max(0, Math.min(1, (sunHeightAt(day.hour) - GLIMMER.high[0]) / (GLIMMER.high[1] - GLIMMER.high[0])));
      const high = sun * sun * (3 - 2 * sun);
      const [ex, ez] = [Math.floor(eye[0]! / GLIMMER.spacing), Math.floor(eye[2]! / GLIMMER.spacing)];
      for (const [dx, dz] of around) {
        if (shown >= GLIMMERS) break;
        const [gx, gz] = [ex + dx, ez + dz];
        const [x, z] = [(gx + scatter(gx, gz, 0)) * GLIMMER.spacing, (gz + scatter(gx, gz, 1)) * GLIMMER.spacing];
        const away = Math.hypot(x - eye[0]!, z - eye[2]!);
        if (away > GLIMMER.radius || scatter(gx, gz, 2) > (GLIMMER.near / Math.max(GLIMMER.near, away)) ** 2) continue;
        const key = (gx + 32768) * 65536 + gz + 32768;
        let y = stakeable.get(key);
        if (y === undefined) {
          if (performance.now() > until) continue;
          y = openAt(x, z) && reaches(x, z) ? landOf(x, z) : NaN;
          stakeable.set(key, y);
        }
        if (Number.isNaN(y)) continue;
        // Under a high sun a column near the eye carries a second mote, a cell or two from the first
        const motes = high > 0.5 && away < GLIMMER.sunlit.close ? 2 : 1;
        for (let m = 0; m < motes && shown < GLIMMERS; m++) {
          const salt = m * 8;
          const [mx, mz] = m ? [x + (scatter(gx, gz, 9) - 0.5) * 4, z + (scatter(gx, gz, 10) - 0.5) * 4] : [x, z];
          const life = GLIMMER.life[0] + (GLIMMER.life[1] - GLIMMER.life[0]) * scatter(gx, gz, 3 + salt);
          const k = (time / life + scatter(gx, gz, 4 + salt)) % 1;
          const at: V3 = [mx, y + GLIMMER.over[0] + (GLIMMER.over[1] - GLIMMER.over[0]) * scatter(gx, gz, 5 + salt) + GLIMMER.rise * k, mz];
          const every = GLIMMER.sunlit.every[0] + (GLIMMER.sunlit.every[1] - GLIMMER.sunlit.every[0]) * scatter(gx, gz, 6 + salt);
          const twinkle = 1 - high * GLIMMER.sunlit.twinkle * (0.5 + 0.5 * Math.sin((time / every + scatter(gx, gz, 7 + salt)) * Math.PI * 2));
          const shine = Math.sin(Math.PI * k) ** 2 * glimmering * twinkle;
          set.write(glimmers[shown++]!, {
            position: at,
            scale: apart(at, eye) * size * (1 + GLIMMER.sunlit.size * high) * (0.5 + 0.5 * shine),
            glow: glow * (1 + GLIMMER.sunlit.glow * high) * shine,
            tint: GLIMMERING as unknown as V3,
          });
        }
      }
    }
    for (let n = shown; n < glimmered; n++) set.write(glimmers[n]!, { scale: 0 });
    glimmered = shown;
  }

  /** Draws each lit hearth's light, flaring as a dawn reaches it. */
  function drawHearths(dt: number, eye: readonly number[]) {
    for (let n = 0; n < HEARTHS; n++) {
      const hearth = hearths[n];
      if (!hearth?.lit) {
        set.write(fires[n]!, { scale: 0 });
        continue;
      }
      hearth.flare = Math.max(0, hearth.flare - dt * 0.8);
      const at = hearthLight(hearth);
      const flicker = 0.88 + 0.12 * Math.sin(time * 9 + n * 2.1) * Math.sin(time * 5.3 + n);
      const glow = HEARTH.glow.day + (HEARTH.glow.night - HEARTH.glow.day) * day.night;
      set.write(fires[n]!, { position: at, scale: Math.max(HEARTH.least, apart(at, eye) * HEARTH.size) * (1 + 0.8 * hearth.flare), glow: glow * flicker * (1 + 3 * hearth.flare * hearth.flare), tint: WARM as unknown as V3 });
    }
  }

  /** Sets a relay where the player stands and stands them on its top, its links growing out from it. */
  function place() {
    const site = siteFor(false);
    if (!site) return tell('Aim at the ground to set a relay');
    if (!site.ok) return tell(site.why);
    const { x, y, z } = site;
    // Its pillar, on a footing of stone down to under the lowest ground round it, and its lamp
    const floor = Math.min(...site.grounds) - 1;
    const plan: { at: V3; kind: number }[] = [];
    for (let up = floor; up < y + STONE; up++) for (let dz = -1; dz <= 1; dz++) for (let dx = -1; dx <= 1; dx++) plan.push({ at: [x + dx, up, z + dz], kind: Kind.stone });
    plan.push({ at: [x, y + STONE, z], kind: Kind.lamp });
    const cells: V3[] = [];
    standing = 'relay';
    rising.start(
      {
        x,
        z,
        half: 1,
        pit: 1,
        big: false,
        cells: plan,
        crown: [x + 0.5, y + STONE + 0.5, z + 0.5],
        lay: (rubble, laid) => {
          for (const { at, kind } of plan) {
            if (blocks.get(...at) !== Kind.air) continue;
            put(...at, kind);
            if (at[1] >= y) cells.push(at);
          }
          for (const { at, kind } of rubble) if (blocks.get(...at) === Kind.air) put(...at, kind);
          laid();
        },
        stood: () => {
          standing = undefined;
          const node: Node = { at: [x + 0.5, y + RELAY_EYE, z + 0.5], range: RANGE.relay, cells, foot: [x, y, z], flare: 0.8, reached: false, step: Infinity, lit: Infinity, warmAt: Infinity, warm: false };
          nodes.push(node);
          warmFrom(node, link(node, time + RISE));
          effects.burst([x + 0.5, y + STONE + 1, z + 0.5], { count: 70, scatter: 3, color: [1.4, 1.6, 2, 1], size: 0.25, life: 0.6 });
        },
      },
    );
    used.place = true;
  }

  /** Takes a relay back: its cells go, its wisp returns and what it joined to the light cools. */
  function take(node: Node) {
    if (ride && (ride.from === node || ride.to === node)) ride = undefined;
    for (const [x, y, z] of node.cells!) put(x, y, z, Kind.air);
    nodes.splice(nodes.indexOf(node), 1);
    links = links.filter((one) => one.a !== node && one.b !== node);
    route = new Set([...route].filter((one) => one.a !== node && one.b !== node));
    restep();
    rewarm();
    used.take = true;
    effects.burst(node.at, { count: 90, scatter: 4, color: [1.2, 1.6, 2.4, 1], size: 0.3, life: 0.7 });
  }

  /**
   * Where tonight's `n`th star falls from where the player is: `STAR.away` from them, on land,
   * clear of every monument and the spawn, as the world's seed and the night pick it.
   */
  function landingOf(n: number): V3 | undefined {
    const next = sequence(SEEDED ^ Math.imul(n + 1, 0x9e3779b1));
    const [px, , pz] = player.position;
    for (let tries = 0; tries < 64; tries++) {
      const bearing = next() * Math.PI * 2;
      const away = STAR.away[0] + next() * (STAR.away[1] - STAR.away[0]);
      const [x, z] = [Math.floor(px + Math.sin(bearing) * away), Math.floor(pz + Math.cos(bearing) * away)];
      const height = terrain.heightAt(x, z);
      if (height === undefined || height <= SEA + 2) continue;
      // Open, gentle land, where a crater reads as one
      const round = [[1, 0], [-1, 0], [0, 1], [0, -1]].map(([dx, dz]) => terrain.heightAt(x + dx! * STAR.level, z + dz! * STAR.level));
      if (round.some((h) => h === undefined || Math.abs(h - height) > STAR.rise)) continue;
      if (Math.hypot(x - spawn[0]!, z - spawn[2]!) < STAR.clear) continue;
      if (monuments.some((one) => Math.hypot(x - one.x, z - one.z) < STAR.clear)) continue;
      // The far maps' height may stand on the crowns of a wood: the burst goes in a little under it
      return [x + 0.5, height - 4, z + 0.5];
    }
    return undefined;
  }

  /** Sends a star down: its streak from the sky, its crater shaped from now. */
  function starfall(chosen?: V3) {
    if (falling) return;
    const at = chosen ?? landingOf(fell++);
    if (!at) return;
    const next = sequence(SEEDED ^ Math.imul(fell, 0x85ebca6b));
    const lean = next() * Math.PI * 2;
    const from: V3 = [at[0] + Math.sin(lean) * STAR.lean, at[1] + STAR.high, at[2] + Math.cos(lean) * STAR.lean];
    const star: Star = {
      at,
      wisps: Array.from({ length: CRATER.wisps }, () => {
        const [turn, out] = [next() * Math.PI * 2, CRATER.ring[0] + Math.sqrt(next()) * (CRATER.ring[1] - CRATER.ring[0])];
        return { at: [at[0] + Math.cos(turn) * out, at[1] + 2, at[2] + Math.sin(turn) * out] as V3, lift: 1.4 + next() * 3, caught: false };
      }),
      core: [at[0], at[1], at[2]],
      poured: false,
      readIn: 0,
      trail: [],
      lit: 0,
      faded: 0,
      dressed: false,
      lip: Array.from({ length: RING_POINTS }, () => Number.NaN),
      ring: [],
      owed: 0,
    };
    falling = { star, from, start: time, burst: fall(at), landed: false, heard: Infinity };
  }

  /** Reads a crater's wisps and lying core onto the land again, as the crater is carved and the maps refine. */
  function settle(star: Star) {
    for (const wisp of star.wisps) {
      const ground = groundOf(wisp.at[0], wisp.at[2]);
      if (ground !== undefined) wisp.at[1] = ground + wisp.lift;
    }
    if (star.dressed) ring(star);
    if (star.core && star !== carrying) {
      const ground = groundOf(star.core[0], star.core[2]);
      if (ground !== undefined) star.core[1] = ground + 1.2;
    }
  }

  /** Lifts the core lying nearest the player within `LIFTS` cells, or sets the carried one down. */
  function haul() {
    if (carrying) {
      setDown(carrying);
      return;
    }
    const body = [player.position[0], player.position[1] + 0.9, player.position[2]];
    const star = stars.find((one) => one.core && apart(one.core, body) < LIFTS);
    if (!star) return;
    carrying = star;
    effects.burst(star.core!, { count: 200, scatter: 6, color: [6, 5, 3, 1], size: 0.35, life: 1 });
  }

  /**
   * Sets the carried core down where the view aims: into the monument it meets, stretching its
   * reach, or on open ground, where a monument stands up.
   */
  function setDown(star: Star) {
    const site = siteFor(true);
    if (!site) return tell('Aim at the ground to set the star down');
    if (!site.ok) return tell(site.why);
    const near = site.into;
    if (near) {
      near.stars++;
      const node = nodes.find((one) => one.monument === near)!;
      node.range = RANGE.monument[near.stars - 1]!;
      node.flare = 1.4;
      warmFrom(node, link(node, time + RISE));
      rings.start([near.x + 0.5, near.top, near.z + 0.5]);
      effects.burst(node.at, { count: 600, scatter: 50, color: [7, 4.5, 1.8, 1], size: 1, life: 2.6 });
      tell(`The monument holds ${near.stars} stars: its links reach ${node.range} cells`);
    } else {
      if (!standMonument(site)) return tell('Wait for the last to stand');
      tell(`A monument rises: monument ${monuments.length + 1}`);
    }
    star.core = undefined;
    carrying = undefined;
  }

  /**
   * Writes line `n` of `into` from `from` to `to`, at least `least` points wide and `WORLD` cells
   * wide near the eye, `pull` of the way towards the eye; a comet brightens and widens towards `hot`.
   */
  function stroke(into: Lines, n: number, from: readonly number[], to: readonly number[], eye: readonly number[], color: readonly number[], w: number, least: number, bends: number, pull: number, hot?: readonly number[]) {
    for (let k = 0; k < bends; k++) {
      const t = k / (bends - 1);
      const point = toward(toward(from, to, t), eye, pull);
      positions.set(point, k * 3);
      const grow = hot ? 1 + t * t : 1;
      widths[k] = Math.min(least * 3, Math.max(least, (WORLD * SPREAD) / Math.max(apart(point, eye), 1))) * grow;
      tints.set([...(hot ? mix(color, hot, t * t) : color.slice(0, 3)), w], k * 4);
    }
    into.write(n, positions.subarray(0, bends * 3), { width: widths.subarray(0, bends), color: tints.subarray(0, bends * 4) });
  }
  /** A link at rest, or a sight's line, opaque with a rim `rim` dark. */
  let ribboned = 0;
  function ribbon(from: readonly number[], to: readonly number[], eye: readonly number[], color: readonly number[], least: number, bends = BENDS, rim = RIM) {
    if (ribboned < RIBBONS) stroke(ribbons, ribboned++, from, to, eye, color, rim, least, bends, 0);
  }
  /** Light running over a link, added on top of it. */
  let glowed = 0;
  function glow(from: readonly number[], to: readonly number[], eye: readonly number[], color: readonly number[], least: number, hot?: readonly number[]) {
    if (glowed < GLOWS) stroke(glows, glowed++, from, to, eye, color, 1, least, BENDS, PULL, hot);
  }
  /** The step a node shows: the one the light is reaching it at now, else the last dawn's. */
  const shownStep = (node: Node) => (node.monument ? 0 : search && node.reached ? node.step : node.lit);

  let dashed = 0;
  function dash(from: readonly number[], to: readonly number[], color: readonly number[]) {
    if (dashed >= DASHES) return;
    tint.set([color[0]!, color[1]!, color[2]!, RIM]);
    dashes.write(dashed++, [...from, ...to], { width: 3, color: tint });
  }
  let balled = 0;
  function bead(position: readonly number[], eye: readonly number[], glow: number, color: readonly number[], size = 0.008) {
    if (balled < BALLS) set.write(balls[balled++]!, { position: position as V3, scale: Math.max(0.5, apart(position, eye) * size), glow, tint: color as V3 });
  }
  /** The ghost of a relay set at `foot`: the outline of its pillar. */
  function ghost([x, y, z]: V3, eye: readonly number[], color: readonly number[]) {
    const [x0, x1, z0, z1, y1] = [x - 1, x + 2, z - 1, z + 2, y + STONE];
    for (const level of [y, y1]) {
      ribbon([x0, level, z0], [x1, level, z0], eye, color, 2.5, 2);
      ribbon([x1, level, z0], [x1, level, z1], eye, color, 2.5, 2);
      ribbon([x1, level, z1], [x0, level, z1], eye, color, 2.5, 2);
      ribbon([x0, level, z1], [x0, level, z0], eye, color, 2.5, 2);
    }
    for (const [cx, cz] of [[x0, z0], [x1, z0], [x1, z1], [x0, z1]] as const) ribbon([cx, y, cz], [cx, y1, cz], eye, color, 2.5, 2);
  }
  const mix = (a: readonly number[], b: readonly number[], t: number) => a.map((v, n) => v + (b[n]! - v) * t);
  const ease = (t: number) => 1 - (1 - t) ** 3;
  /** Whether the hour went past `at` since the last frame, however it came past it. */
  const past = (was: number, now: number, at: number) => (now >= was ? was < at && now >= at : was < at || now >= at);

  /**
   * Moves the night on: counts nights, and on every second one sends a star down at its hour. A
   * called dawn that skips past a star's hour owes it, and the next night sends it down.
   */
  function night(was: number, now: number, skipped: boolean) {
    if (past(was, now, DUSK)) {
      nights++;
      const next = sequence(SEEDED ^ Math.imul(nights, 0x27d4eb2d));
      const own = nights % 2 === 1 && !called;
      due = own || owed ? (STAR.hours[0] + next() * (STAR.hours[1] - STAR.hours[0])) % 24 : undefined;
      if (!own) owed = false;
      called = false;
    }
    if (due !== undefined && past(was, now, due)) {
      due = undefined;
      if (skipped) owed = true;
      else starfall();
    }
  }

  /** The falling star: its streak, the burst and flash where it lands, and the thump that follows. */
  function drawFall(eye: readonly number[]) {
    if (!falling) return;
    const { star, from } = falling;
    const t = (time - falling.start) / STAR.streak;
    if (t < 1) {
      const head = toward(from, star.at, t * t);
      glow(toward(from, star.at, Math.max(0, t - 0.3) ** 2), head, eye, STREAK_LIGHT, 4, STREAK_HOT);
      bead(head, eye, 24, WHITE, 0.004);
      return;
    }
    if (!falling.landed) {
      falling.landed = true;
      falling.burst();
      struck?.(star.at);
      stars.push(star);
      star.trail = trailTo(star.at);
      // The trail lights up once the strike's light has mostly faded
      star.lit = time + STRIKE.rise + STRIKE.fades * 0.5;
      falling.heard = time + apart(star.at, eye) / STAR.sound;
    }
    // The strike lights the sky over the land between, which stands dark against it, and fades
    const since = time - falling.start - STAR.streak;
    if (since < STRIKE.rise + STRIKE.fades) {
      const fade = (1 - Math.max(0, since - STRIKE.rise) / STRIKE.fades) ** 2;
      const [dx, dz] = [star.at[0] - eye[0]!, star.at[2] - eye[2]!];
      const flat = Math.hypot(dx, dz) || 1;
      const lift = Math.max(0, (star.at[1] - eye[1]!) / flat) + STRIKE.lift;
      const length = Math.hypot(1, lift);
      flare([dx / flat / length, lift / length, dz / flat / length], STARRY.map((v) => v * STRIKE.peak * Math.min(1, since / STRIKE.rise) * fade));
    } else flare([0, 1, 0], [0, 0, 0]);
    if (time >= falling.heard) {
      audio.thump(Math.min(1, Math.max(0.25, 1800 / Math.max(1, apart(star.at, eye)))));
      falling = undefined;
    }
  }

  /** The least height a trail's `n`th wisp may hang at: `CANOPY_CLEAR.over` over the highest cell on the way to the wisps either side. */
  function overTrees(trail: readonly Wisp[], n: number) {
    const { at } = trail[n]!;
    let top = -Infinity;
    for (const m of [n - 1, n + 1]) {
      const other = trail[m];
      if (!other) continue;
      const span = Math.hypot(other.at[0] - at[0], other.at[2] - at[2]);
      for (let t = 0; t <= span; t += CANOPY_CLEAR.every) {
        const [x, z] = [Math.floor(at[0] + ((other.at[0] - at[0]) * t) / (span || 1)), Math.floor(at[2] + ((other.at[2] - at[2]) * t) / (span || 1))];
        top = Math.max(top, blocks.holds(x, z) ? (blocks.roof(x, z) ?? landOf(x, z)) : landOf(x, z) + (terrain.treeAt(x, z) ? tallest : 0));
      }
    }
    return top + CANOPY_CLEAR.over;
  }

  /**
   * The trail to a star landed at `at`, from the monument nearest it, or from where the player is
   * when there is none: a path that meanders aside of the straight line and leans into the low
   * land, closing on the crater, with wisps strewn along it as `TRAIL_WISPS` says.
   */
  function trailTo(at: V3): Wisp[] {
    const nearest = [...monuments].sort((a, b) => Math.hypot(a.x - at[0], a.z - at[2]) - Math.hypot(b.x - at[0], b.z - at[2]))[0];
    const from = nearest ? [nearest.x + 0.5, nearest.z + 0.5] : [player.position[0], player.position[2]];
    const length = Math.hypot(at[0] - from[0]!, at[2] - from[1]!);
    const [ux, uz] = [(at[0] - from[0]!) / length, (at[2] - from[1]!) / length];
    const next = sequence(SEEDED ^ Math.imul(Math.floor(at[0]) * 73 + Math.floor(at[2]), 0x6a09e667));
    const between = (range: readonly number[]) => range[0]! + next() * (range[1]! - range[0]!);
    const octaves = TRAIL_WISPS.swing.map((swing, n) => ({ swing: swing * length, cycles: between(TRAIL_WISPS.cycles[n]!), phase: next() * Math.PI * 2 }));
    // The path's sideways offset every `step` cells: two swings, closing at both ends, leaning towards low land
    const count = Math.max(2, Math.ceil(length / TRAIL_WISPS.step));
    const aside = Array.from({ length: count + 1 }, (_, n) => {
      const t = n / count;
      const close = Math.sin(Math.PI * t) ** 0.7;
      const swung = close * octaves.reduce((sum, { swing, cycles, phase }) => sum + swing * Math.sin(Math.PI * 2 * cycles * t + phase), 0);
      const [x, z] = [from[0]! + ux * length * t - uz * swung, from[1]! + uz * length * t + ux * swung];
      let best = { off: 0, cost: terrain.heightAt(x, z) ?? Infinity };
      for (const lean of TRAIL_WISPS.lean) {
        for (const off of [-lean, lean]) {
          const cost = (terrain.heightAt(x - uz * off, z + ux * off) ?? Infinity) + TRAIL_WISPS.cost * lean;
          if (cost < best.cost) best = { off, cost };
        }
      }
      return swung + best.off * Math.min(1, close * 2);
    });
    for (let pass = 0; pass < 3; pass++) {
      for (let n = 1; n < count; n++) aside[n] = (aside[n - 1]! + 2 * aside[n]! + aside[n + 1]!) / 4;
    }
    // The path as points, and how far along it each lies
    const path = aside.map((off, n) => [from[0]! + ux * (length * n) / count - uz * off, from[1]! + uz * (length * n) / count + ux * off] as const);
    const runs = [0];
    for (let n = 1; n <= count; n++) runs.push(runs[n - 1]! + Math.hypot(path[n]![0] - path[n - 1]![0], path[n]![1] - path[n - 1]![1]));
    const total = runs[count]!;
    const pointAt = (along: number) => {
      let n = 1;
      while (n < count && runs[n]! < along) n++;
      const t = (along - runs[n - 1]!) / (runs[n]! - runs[n - 1]! || 1);
      return [path[n - 1]![0] + (path[n]![0] - path[n - 1]![0]) * t, path[n - 1]![1] + (path[n]![1] - path[n - 1]![1]) * t] as const;
    };
    // Its swells: crests where the land lies low against the land ahead, or under water, apart
    const heightAt = (along: number) => terrain.heightAt(...pointAt(along)) ?? SEA;
    const [first, last] = [TRAIL_WISPS.clear[0] + TRAIL_WISPS.climb[1], total - TRAIL_WISPS.clear[1] - TRAIL_WISPS.climb[1]];
    const crests: { along: number; score: number }[] = [];
    for (let along = first; along <= last; along += 300) {
      const here = heightAt(along);
      let ahead = here;
      for (let out = 300; out <= TRAIL_WISPS.view; out += 300) ahead = Math.max(ahead, heightAt(along + out));
      crests.push({ along, score: ahead - here + (here <= SEA + 2 ? 60 : 0) + next() * 40 });
    }
    crests.sort((a, b) => b.score - a.score);
    const swells: { along: number; high: number; climb: number }[] = [];
    const most = Math.min(TRAIL_WISPS.most, Math.max(1, Math.round(total / TRAIL_WISPS.swells)));
    for (const crest of crests) {
      if (swells.length >= most) break;
      const climb = between(TRAIL_WISPS.climb);
      if (swells.some((one) => Math.abs(one.along - crest.along) < one.climb + climb + 400)) continue;
      swells.push({ along: crest.along, high: between(TRAIL_WISPS.high), climb });
    }
    /** The trail's height over the land along it: low, swelling in raised cosines to each crest. */
    const liftAt = (along: number) =>
      swells.reduce<number>((height, { along: crest, high, climb }) => {
        const t = Math.min(1, Math.abs(along - crest) / climb);
        return Math.max(height, TRAIL_WISPS.low + (high - TRAIL_WISPS.low) * 0.5 * (1 + Math.cos(Math.PI * t)));
      }, TRAIL_WISPS.low);
    // Wisps strewn along it: mostly a gap apart, now and then a loose cluster, now and then a longer gap
    const wisps: Wisp[] = [];
    const lay = (along: number) => {
      const [x, z] = pointAt(along);
      const [sx, sz] = [(next() - 0.5) * 16, (next() - 0.5) * 16];
      const hover = Math.max(8, liftAt(along) + between(TRAIL_WISPS.jitter));
      wisps.push({ at: [x + sx, landOf(x + sx, z + sz) + hover, z + sz], along, hover, phase: next() * Math.PI * 2, taken: -Infinity });
    };
    const end = total - DRESS.rim[1] - 10;
    for (let along = between(TRAIL_WISPS.gaps) * 0.5; along < end && wisps.length < TRAILS; ) {
      lay(along);
      const roll = next();
      if (roll < TRAIL_WISPS.cluster.chance) {
        for (let more = Math.floor(between(TRAIL_WISPS.cluster.count)) - 1; more > 0 && along < end; more--) {
          along += between(TRAIL_WISPS.cluster.gaps);
          lay(along);
        }
        along += between(TRAIL_WISPS.gaps);
      } else along += between(roll < TRAIL_WISPS.cluster.chance + TRAIL_WISPS.long.chance ? TRAIL_WISPS.long.gaps : TRAIL_WISPS.gaps);
    }
    return wisps;
  }

  /** The trails' wisps, drifting over the land as it is known near the eye, a wave running along each towards its star. */
  const drifted: V3 = [0, 0, 0];
  /** Where the eye was a frame ago, the trail's way at the wisp last ridden, and how many have been ridden in a row. */
  const was: V3 = [NaN, 0, 0];
  const way: V3 = [0, 0, 0];
  let chain = 0;
  /** Rides a trail's `n`th wisp, met at `at`: a push towards the next wisp the way the eye moves along the trail, and its burst and whoosh. */
  function rideTrail(trail: readonly Wisp[], n: number, at: readonly number[], eye: readonly number[]) {
    const [back, ahead] = [trail[Math.max(0, n - 1)]!.at, trail[Math.min(trail.length - 1, n + 1)]!.at];
    const next = dot(player.velocity, minus(ahead, back)) >= 0 ? ahead : back;
    for (let axis = 0; axis < 3; axis++) way[axis] = next[axis]! - at[axis]!;
    const length = Math.hypot(...way) || 1;
    for (let axis = 0; axis < 3; axis++) way[axis] = way[axis]! / length;
    chain = player.riding > 0 ? chain + 1 : 1;
    const { rides } = TRAIL_WISPS;
    player.ride(way, rides[Math.min(chain, rides.length) - 1]!);
    player.boost();
    effects.caught(at, eye, way, 0.4);
    audio.whoosh(Math.min(chain, rides.length) / rides.length);
  }
  function drawTrails(dt: number, eye: readonly number[]) {
    let trailed = 0;
    const light = TRAIL_WISPS.day + (TRAIL_WISPS.night - TRAIL_WISPS.day) * day.night;
    const [aside, bob] = TRAIL_WISPS.drift;
    // A jump of the eye, as at a teleport, sweeps past nothing
    if (!(apart(was, eye) < 60)) was.splice(0, 3, eye[0]!, eye[1]!, eye[2]!);
    for (let s = stars.length - 1; s >= 0; s--) {
      const star = stars[s]!;
      if (!star.trail.length) continue;
      if (star.core === undefined || star === carrying) star.faded = Math.min(1, star.faded + dt / TRAIL_WISPS.fades);
      if (star.faded >= 1) {
        star.trail = [];
        continue;
      }
      const left = 1 - star.faded;
      star.trail.forEach((wisp, n) => {
        const { at, along, hover, phase } = wisp;
        if (trailed >= TRAILS) return;
        const away = apart(at, eye);
        if (away < CANOPY_CLEAR.near) {
          const over = overTrees(star.trail, n);
          wisp.over = over >= (wisp.over ?? -Infinity) ? over : wisp.over! + (over - wisp.over!) * Math.min(1, dt * CANOPY_CLEAR.sinks);
        }
        if (away < 1500) at[1] = Math.max(landOf(at[0], at[2]) + hover, wisp.over ?? -Infinity);
        // Each wisp lights as the run out from the monument reaches it, flaring as it does
        const since = time - star.lit - along / TRAIL_WISPS.run;
        const gone = time - wisp.taken;
        if (since < 0 || gone < TRAIL_WISPS.back) return;
        const pop = Math.max(0, 1 - Math.min(since, gone - TRAIL_WISPS.back) / TRAIL_WISPS.pops) ** 2;
        const wave = Math.max(0, Math.sin(time * TRAIL_WISPS.wave - along * TRAIL_WISPS.ripple)) ** 6;
        drifted[0] = at[0] + Math.sin(time * 0.31 + phase) * aside;
        drifted[1] = at[1] + Math.sin(time * 0.6 + phase * 2.3) * bob;
        drifted[2] = at[2] + Math.cos(time * 0.23 + phase * 1.7) * aside;
        if ((player.flying || player.gliding) && left === 1 && away < 100 && passing(was, eye, drifted, TRAIL_WISPS.reach[0] / TRAIL_WISPS.reach[1]) < TRAIL_WISPS.reach[0]) {
          wisp.taken = time;
          rideTrail(star.trail, n, drifted, eye);
          return;
        }
        set.write(trails[trailed++]!, { position: drifted, scale: Math.max(1, away * TRAIL_WISPS.size) * (1 + 0.25 * wave + 0.8 * pop) * left, glow: light * (0.7 + 0.6 * wave + 1.6 * pop) * left, tint: WISPY as unknown as V3 });
      });
    }
    was.splice(0, 3, eye[0]!, eye[1]!, eye[2]!);
    for (let n = trailed; n < TRAILS; n++) set.write(trails[n]!, { scale: 0 });
  }

  /** Lays a star's crater's dressing: black glass over its walls, its lip found and lit. Says whether it could. */
  function dress(star: Star) {
    const [cx, cz] = [Math.floor(star.at[0]), Math.floor(star.at[2])];
    // The crater is shaped round where the star struck, so its floor lies a set depth under it however far the land is known
    const floor = Math.round(star.at[1]) - DEEP;
    const [r0, r1] = DRESS.rim;
    blocks.stamp([shapeIn([cx - r1, floor - 4, cz - r1], [r1 * 2 + 1, DEEP + 40, r1 * 2 + 1], Kind.glass, Mode.coat, (x, _y, z) => {
      const out = Math.hypot(x - cx, z - cz);
      return out >= r0 && out <= r1;
    })]);
    star.dressed = true;
    ring(star);
    return true;
  }

  /**
   * Finds a crater's lip where the volume holds it, the crest where the land stops rising out from
   * its floor, and lays the ring of light along it on the bare land; where it is not found yet, the
   * ring keeps as far out as the farthest found, so it stays out of the bowl.
   */
  function ring(star: Star) {
    const floor = Math.round(star.at[1]) - DEEP;
    star.lip.forEach((_, n) => {
      const turn = (n / RING_POINTS) * Math.PI * 2;
      const [ux, uz] = [Math.cos(turn), Math.sin(turn)];
      const at = (r: number) => [star.at[0] + ux * r, star.at[2] + uz * r] as const;
      const held = (r: number) => blocks.holds(Math.floor(at(r)[0]), Math.floor(at(r)[1]));
      for (let r = DRESS.lip[0]; r < DRESS.lip[1] && held(r + 3); r++) {
        const here = soilOf(...at(r));
        if (here > floor + 8 && soilOf(...at(r + 3)) <= here) {
          star.lip[n] = r;
          break;
        }
      }
    });
    const found = star.lip.filter((r) => !Number.isNaN(r));
    const farthest = found.length ? Math.max(...found) : DRESS.rim[1] - 1;
    star.ring = star.lip.map((r, n) => {
      const turn = (n / RING_POINTS) * Math.PI * 2;
      const out = Number.isNaN(r) ? farthest : r;
      const [x, z] = [star.at[0] + Math.cos(turn) * out, star.at[2] + Math.sin(turn) * out];
      return [x, soilOf(x, z) + 0.7, z];
    });
  }

  /** A crater's dressing as it lives on while its star lies: the ring along its lip and embers off its lava. */
  function dressing(star: Star, dt: number, eye: readonly number[], away: number) {
    if (!star.core || !star.dressed) return;
    const flicker = 0.75 + 0.25 * Math.sin(time * 5.3) * Math.sin(time * 3.1);
    star.ring.forEach((point, n) => glow(point, star.ring[(n + 1) % RING_POINTS]!, eye, EMBER.map((v) => v * 1.8 * (n % 3 === 0 ? flicker : 1)), 3));
    if (away > DRESS.spits) return;
    for (star.owed += dt * DRESS.embers; star.owed >= 1; star.owed--) {
      const [turn, out] = [Math.random() * Math.PI * 2, Math.random() * DRESS.rim[0] * 0.6];
      const [x, z] = [star.at[0] + Math.cos(turn) * out, star.at[2] + Math.sin(turn) * out];
      effects.burst([x, landOf(x, z) + 2, z], { count: 3, scatter: 9, color: [8, 2.6, 0.5, 1], size: 0.45, life: 2.2 });
    }
  }

  /** The craters' wisps and the stars' cores: caught or lifted near the player, drawn near the eye. */
  function drawStars(dt: number, eye: readonly number[]) {
    const body = [player.position[0], player.position[1] + 0.9, player.position[2]];
    let gleamed = 0;
    let cored = 0;
    for (const star of stars) {
      const away = Math.hypot(star.at[0] - eye[0]!, star.at[2] - eye[2]!);
      if (away < CRATER.near && (star.readIn -= dt) <= 0) {
        star.readIn = CRATER.every;
        settle(star);
      }
      if (!star.poured && away < 300) star.poured = pour(star.at);
      if (!star.dressed && away < DRESS.near) dress(star);
      dressing(star, dt, eye, away);
      for (const wisp of star.wisps) {
        if (wisp.caught || Math.hypot(wisp.at[0] - eye[0]!, wisp.at[2] - eye[2]!) > CRATER.near) continue;
        if (apart(wisp.at, body) < CATCH) {
          wisp.caught = true;
          given++;
          player.boost();
          effects.caught(wisp.at, player.eye, player.gliding ? player.velocity : [0, 0, 0]);
          continue;
        }
        if (gleamed >= GLEAMS) continue;
        const bob = Math.sin(time * 1.3 + wisp.lift * 9) * 0.4;
        set.write(gleams[gleamed++]!, { position: [wisp.at[0], wisp.at[1] + bob, wisp.at[2]], scale: 0.55, glow: 3 + Math.sin(time * 3 + wisp.lift * 5), tint: WISPY as unknown as V3 });
      }
      if (!star.core || cored >= CORES) continue;
      if (star === carrying) {
        // Held in front of the body, low in the middle of the view wherever it looks
        const held = facing(player.yaw, player.pitch - CARRIED.below);
        star.core.splice(0, 3, eye[0]! + held[0] * CARRIED.out, eye[1]! + held[1] * CARRIED.out, eye[2]! + held[2] * CARRIED.out);
      }
      const near = apart(star.core, eye);
      const pulse = 1 + 0.15 * Math.sin(time * 4);
      set.write(cores[cored++]!, {
        position: star.core,
        scale: star === carrying ? CARRIED.radius : Math.max(0.9, near * 0.004),
        glow: (star === carrying ? CARRIED.glow : 10) * pulse,
        tint: STARRY as unknown as V3,
      });
    }
    drawTrails(dt, eye);
    for (let n = gleamed; n < GLEAMS; n++) set.write(gleams[n]!, { scale: 0 });
    for (let n = cored; n < CORES; n++) set.write(cores[n]!, { scale: 0 });
  }

  return {
    monuments,
    nodes,
    renderer: set.renderer(),
    ribbons: [ribbons.drawing, dashes.drawing, outlines.drawing],
    /** What stands up, block by block, until it is laid into the land. */
    rising: rising.renderer,
    /** The light running over the links, a falling star and the rings, added after the sky. */
    overSky: [glows.drawing, rings.drawing],

    /** How fast the air rises at a point over a monument or a lit relay, in cells a second. */
    updraft(x: number, y: number, z: number) {
      let rise = 0;
      for (const monument of monuments) {
        const off = Math.hypot(x - monument.x - 0.5, z - monument.z - 0.5) / THERMAL.radius;
        const above = y - monument.top;
        if (off >= 1 || y < monument.base || above > THERMAL.over + THERMAL.fades) continue;
        rise = Math.max(rise, THERMAL.rise * (1 - off * off) * Math.min(1, (THERMAL.over + THERMAL.fades - above) / THERMAL.fades));
      }
      // A gentler lift over each relay the last dawn lit, so the light's reach can be flown
      for (const node of nodes) {
        if (!node.foot || node.lit === Infinity) continue;
        const [fx, fy, fz] = node.foot;
        const off = Math.hypot(x - fx - 0.5, z - fz - 0.5) / LIFT.radius;
        const above = y - fy - STONE - 1;
        if (off >= 1 || y < fy || above > LIFT.over + LIFT.fades) continue;
        rise = Math.max(rise, LIFT.rise * (1 - off * off) * Math.min(1, (LIFT.over + LIFT.fades - above) / LIFT.fades));
      }
      return rise;
    },

    carry,

    /** Takes back the relay the player stands on or looks at from close; else sets one where they stand. */
    use() {
      if (search) return;
      const node = aiming();
      if (node) take(node);
      else place();
    },

    /** Lifts a star's core lying near the player, or sets the carried one down. */
    haul,

    /** Whether the player carries a star's core. */
    get carrying() {
      return carrying !== undefined;
    },

    /** Holds or lets go of the sight: what a relay set here would see. */
    sight(held: boolean) {
      sighting = held;
      sighted = 0;
      if (held) used.sight = true;
      else sight = undefined;
    },

    reaches,

    /** Shows the motes over ground a hearth may be staked on, as while the player carries a gable, or hides them. */
    glimmer(shown: boolean) {
      staking = shown;
    },

    /** Whether the glimmer shows. */
    get glimmering() {
      return staking;
    },

    /**
     * Adds a hearth whose stone stands at `at`: each dawn whose light shines on it runs down to it
     * from the node that reaches it first, and lights it. `reached` hears of each, and whether it
     * was the first. Returns whether it is lit and a way to take it back, or none when `HEARTHS` stand.
     */
    hearth(at: readonly number[], reached?: (first: boolean) => void) {
      if (hearths.length >= HEARTHS) return undefined;
      const hearth: Hearth = { at: [at[0]!, at[1]!, at[2]!], lit: false, flare: 0, reached };
      hearths.push(hearth);
      return {
        get lit() {
          return hearth.lit;
        },
        remove() {
          const n = hearths.indexOf(hearth);
          if (n >= 0) hearths.splice(n, 1);
        },
      };
    },

    /** Hands the player a star's core to carry, as if lifted from its crater: a debug key. */
    hand() {
      if (carrying) return;
      const star: Star = { at: [1e9, 0, 1e9], wisps: [], core: [...player.eye], poured: true, readIn: Infinity, trail: [], lit: 0, faded: 1, dressed: true, lip: [], ring: [], owed: 0 };
      stars.push(star);
      carrying = star;
    },

    /** Where the view would set the carried star, `big`, or a relay now, and whether it may: for a test or the console. */
    aim(big: boolean) {
      const site = siteFor(big);
      return site && { x: site.x, y: site.y, z: site.z, ok: site.ok, why: site.why, into: site.into !== undefined };
    },

    /** What stands up now, if anything. */
    get standing() {
      return standing;
    },

    /** Calls the next first light at once. */
    dawn() {
      if (search) return;
      used.dawn = true;
      skipping = true;
      day.hour = FIRST_LIGHT - 0.01;
    },

    /** Sends a star down at once, from the dark, onto the land at `at` or where stars fall: a debug key. Says whether one falls. */
    star(at?: readonly number[]) {
      if (falling) return false;
      used.star = true;
      // A star called tonight is tonight's star
      if (day.night < 0.5) {
        day.hour = 23.4;
        called = true;
      }
      due = undefined;
      starfall(at && [at[0]!, at[1]!, at[2]!]);
      return falling !== undefined;
    },

    /** The wisps the player carries, for the pips in the corner. */
    get wisps() {
      return carried();
    },

    /** A line for the corner: what the sight says a relay here would get. */
    get note() {
      if (carrying) {
        if (!starSite) return '★ carrying a star: aim at open ground';
        if (!starSite.ok) return `★ ${starSite.why}`;
        return starSite.into ? '★ set the star into this monument' : '★ a monument will rise here';
      }
      if (!sight) return '';
      if (sight.site && !sight.site.ok) return sight.site.why;
      if (!sight.fits) return sight.step < Infinity ? `light here: step ${sight.step} of ${LAST}` : 'no light reaches here';
      return sight.step <= LAST ? `a relay here: step ${sight.step} of ${LAST}${sight.step === LAST ? ', the last' : ''}` : 'a relay here: no light reaches it';
    },

    /** A line for a test or the console. */
    get status() {
      return `Monuments ${monuments.length} (${monuments.map((one) => one.stars).join(', ')} stars) · wisps ${carried()} · relays ${relays().length} · stars ${stars.length}`;
    },

    /** A key the player needs now and has not used yet, as a short line, or none. */
    get prompt() {
      if (carrying) return 'C  set the star down';
      const body = [player.position[0], player.position[1] + 0.9, player.position[2]];
      if (stars.some((one) => one.core && apart(one.core, body) < LIFTS)) return 'C  lift the star';
      if (aimed && !used.take) return 'E  take back';
      if (!used.sight) return 'Hold X  sight';
      if (!used.place && carried() > 0) return 'E  place a relay';
      if (!used.dawn && relays().length > 0) return 'N  call the dawn';
      if (!used.star && used.dawn) return 'Y  call a star';
      return '';
    },

    update(dt: number, eye: readonly number[]) {
      time += dt;
      if (!sited) site();
      if (raising) {
        // The player stands on the monument's top until its cells are laid under them
        player.position.splice(0, 3, ...raising.top);
        player.velocity.fill(0);
        if (raising.laid) raising = undefined;
      }
      // First light sets the search out, however the hour came past it; dusk counts the nights
      const now = day.hour;
      const passed = past(hour, now, FIRST_LIGHT);
      night(hour, now, skipping);
      skipping = false;
      hour = now;
      if (passed && !search && nodes.length) dawn();
      aimed = search ? undefined : aiming();
      starSite = carrying ? siteFor(true) : undefined;
      outline(starSite ?? (sighting ? sight?.site : undefined));
      if (sighting && (sighted -= dt) <= 0) {
        sighted = 0.1;
        look();
      }

      ribboned = glowed = dashed = balled = 0;
      // Nodes turning warm flare as they join the light
      for (const node of nodes) {
        const warm = time >= node.warmAt;
        if (warm && !node.warm && node.cells) {
          node.flare = 1;
          effects.burst(node.at, { count: 120, scatter: 5, color: [6, 3.6, 1.2, 1], size: 0.35, life: 0.8 });
        }
        node.warm = warm;
      }
      // The network: each link grown out from where it was made, cold, reached by the light or run along by it
      for (const one of links) {
        const grown = one.born === -Infinity ? 1 : ease(Math.min(1, Math.max(0, (time - one.born) / GROW)));
        if (grown <= 0) continue;
        if (!one.arrived && grown >= 1) {
          one.arrived = true;
          one.b.flare = Math.max(one.b.flare, 0.5);
          effects.burst(one.b.at, { count: 40, scatter: 3, color: one.b.warm ? [5, 3, 1.2, 1] : [2, 2.6, 4, 1], size: 0.3, life: 0.5 });
        }
        const end = toward(one.a.at, one.b.at, grown);
        const onRoute = rideable(one);
        // While the light searches, the links at rest dim so its runs stand out
        const rest = onRoute ? ROUTE.map((v) => v * STEPS.link[Math.min(LAST, Math.max(1, Math.max(shownStep(one.a), shownStep(one.b)))) - 1]!) : (one.a.warm && one.b.warm && (passes(one.a) || passes(one.b)) ? JOINED : COLD_LINK).map((v) => (search ? v * 0.5 : v));
        const fresh = one.born === -Infinity ? 1 : Math.min(1, Math.max(0, (time - one.born - GROW) / 0.5));
        ribbon(one.a.at, end, eye, mix(FRESH, rest, fresh), onRoute ? 4.5 : 3.5, BENDS, onRoute ? ROUTE_RIM : RIM);
        if (grown < 1) bead(end, eye, 120, WHITE, 0.006);
      }
      // What a relay set here would see, and its ghost, warm where the light would reach it
      const core = rising.update(dt);
      if (core) bead(core, eye, 10, STARRY, 0.006);
      if (sight) {
        ghost(sight.foot, eye, !sight.fits ? UNFIT : sight.step <= LAST ? GHOST : DARK);
        for (const { to, clear } of sight.seen) {
          ribbon(sight.from, to, eye, clear ? SEEN : BLOCKED, 3);
          if (!clear) bead(to, eye, 40, RED, 0.004);
        }
        for (const to of sight.far) dash(sight.from, to, FAR);
      }

      // The ride shows: the stream brightens ahead of the glider, streaks fixed along it rush past, and a soft light rides with it
      if (ride) {
        const [a, b] = [over(ride.from), over(ride.to)];
        const length = apart(a, b);
        const s = Math.max(0, Math.min(length, ride.along));
        const at = toward(ride.from.at, ride.to.at, s / length);
        const ahead = ride.speed >= 0 ? Math.min(length, s + 70) : Math.max(0, s - 70);
        glow(toward(ride.from.at, ride.to.at, ahead / length), at, eye, TRAIL.map((v) => v * 0.4), 4, HOT);
        for (let mark = Math.ceil((s - 90) / 14) * 14; mark < s + 90; mark += 14) {
          if (mark < 0 || mark + 5 > length) continue;
          glow(toward(ride.from.at, ride.to.at, mark / length), toward(ride.from.at, ride.to.at, (mark + 5) / length), eye, STREAK, 2.5);
        }
        bead(at, eye, 30 + 20 * Math.sin(time * 7), WARM, 0.005);
      }

      if (search) {
        search.time += dt;
        for (const pulse of search.pulses) {
          const along = (search.time - pulse.start) * PULSE;
          if (along < 0) continue;
          const position = toward(pulse.from.at, pulse.to.at, Math.min(along, pulse.reach) / pulse.link.length);
          if (along >= pulse.reach && !pulse.ended) {
            pulse.ended = true;
            if (pulse.wins) {
              search.lit.add(pulse.link);
              arrive(pulse.to);
            } else effects.burst(position, { count: 30, scatter: 4, color: [3, 1, 0.3, 1], size: 0.3, life: 0.7 });
          }
          // The run behind the light: a run that reached its node stays, the rest fade once they end
          const fade = pulse.ended && !pulse.wins ? 1 - (search.time - pulse.ends) / FADES : 1;
          if (fade > 0) glow(pulse.from.at, position, eye, TRAIL.map((v) => v * fade), 3.5);
          if (!pulse.ended) {
            // The light's head and the comet behind it
            glow(toward(pulse.from.at, pulse.to.at, Math.max(0, along - COMET) / pulse.link.length), position, eye, TRAIL, 3.5, HOT);
            bead(position, eye, 120, WHITE, 0.006);
          } else if (!pulse.wins || !pulse.leads) {
            // A light that dies gutters out where it stops
            const k = (search.time - pulse.ends) / GUTTER;
            if (k < 1) bead(position, eye, 120 * (1 - k) ** 2 * (0.55 + 0.45 * Math.sin(time * 47 + pulse.start * 13)), mix(WHITE, EMBER, k), 0.006 * (1 - 0.5 * k));
          }
        }
        // The light coming down to each hearth it shines on
        for (const kindling of search.kindlings) {
          const along = (search.time - kindling.start) * PULSE;
          if (along < 0) continue;
          const to = hearthLight(kindling.hearth);
          const position = toward(kindling.from.at, to, Math.min(along, kindling.length) / kindling.length);
          if (along >= kindling.length && !kindling.ended) {
            kindling.ended = true;
            kindle(kindling.hearth);
          }
          glow(kindling.from.at, position, eye, TRAIL, 3.5);
          if (!kindling.ended) {
            glow(toward(kindling.from.at, to, Math.max(0, along - COMET) / kindling.length), position, eye, TRAIL, 3.5, HOT);
            bead(position, eye, 120, WHITE, 0.006);
          }
        }
        if (search.time > search.ends) {
          route = search.lit;
          for (const node of nodes) node.lit = node.reached ? node.step : Infinity;
          search = undefined;
        }
      }
      rings.update(dt);
      drawFall(eye);
      drawStars(dt, eye);

      // Each node's light: a monument burns, a relay as bright as its step from the last dawn,
      // faint where the light will reach it, cold where it will not; the one E would take back shimmers
      nodes.forEach((node, n) => {
        node.flare = Math.max(0, node.flare - dt * 1.2);
        const away = apart(node.at, eye);
        const shimmer = node === aimed ? 0.5 + 0.5 * Math.sin(time * 12) : 0;
        const shown = shownStep(node);
        const step = Math.min(LAST, shown) - 1;
        const lit = !node.monument && shown < Infinity;
        const bright = node.monument ? 5 + node.monument.stars : lit ? STEPS.glow[step]! : node.warm ? 1.8 : 2.5;
        const radius = node.monument ? Math.max(1, away * 0.0042) * (0.85 + 0.15 * node.monument.stars) : lit ? Math.max(0.5, away * STEPS.size[step]!) : Math.max(0.35, away * 0.0025);
        // A lit relay's beacon stands over it, taller and brighter nearer its source
        if (lit) {
          const top: V3 = [node.at[0], node.at[1] + STEPS.beacon[step]!, node.at[2]];
          glow(top, node.at, eye, WARM.map((v) => v * STEPS.shine[step]! * 0.15), STEPS.width[step]!, WARM.map((v) => v * STEPS.shine[step]!));
        }
        set.write(lights[n]!, {
          position: node.at,
          scale: radius * (1 + 0.6 * node.flare + 0.4 * shimmer),
          glow: bright * (1 + 3 * node.flare * node.flare) + 4 * shimmer,
          tint: node.monument ? (WARM as unknown as V3) : node === aimed ? (WHITE as unknown as V3) : lit || node.warm ? (WARM as unknown as V3) : (DIM as unknown as V3),
        });
      });
      for (let n = nodes.length; n < lights.length; n++) set.write(lights[n]!, { scale: 0 });
      drawGlimmer(dt, eye);
      drawHearths(dt, eye);
      for (let n = balled; n < BALLS; n++) set.write(balls[n]!, { scale: 0 });
      set.flush();
      ribbons.shown = ribboned;
      glows.shown = glowed;
      dashes.shown = dashed;

      // Rising motes in the thermals of the monuments near the eye
      for (let n = 0; n < MONUMENTS; n++) {
        const monument = monuments[n];
        const near = monument !== undefined && Math.hypot(monument.x - eye[0]!, monument.z - eye[2]!) < 600;
        effects.column(n, monument ? [monument.x + 0.5, monument.top + THERMAL.over / 2, monument.z + 0.5] : [0, 0, 0], near ? 90 : 0);
      }
    },

    /** Whether a stream carries the player now, and how fast. */
    get riding() {
      return ride && { from: nodes.indexOf(ride.from), to: nodes.indexOf(ride.to), speed: ride.speed };
    },

    /** Hands over wisps, for a test or the console. */
    give(count: number) {
      given += count;
    },

    /** The network and the search, for a look from the console or a test. */
    debug: () => ({
      links: links.map(({ a, b, length }) => ({ a: nodes.indexOf(a), b: nodes.indexOf(b), length: Math.round(length) })),
      steps: nodes.map((node) => node.step),
      lit: nodes.map((node) => node.lit),
      searching: search !== undefined,
      owed,
      chain,
      route: [...route].map(({ a, b }) => [nodes.indexOf(a), nodes.indexOf(b)]),
      stars: stars.map((star) => ({ at: star.at.map(Math.round), core: star.core?.map(Math.round), wisps: star.wisps.filter((wisp) => !wisp.caught).length, trail: star.trail.map((wisp) => wisp.at.map(Math.round)), path: star.trail.map((wisp) => ({ along: Math.round(wisp.along), hover: Math.round(wisp.hover), taken: wisp.taken })), dressed: star.dressed })),
      falling: falling && { at: falling.star.at.map(Math.round), landed: falling.landed },
      hearths: hearths.map((hearth) => ({ at: hearth.at.map(Math.round), lit: hearth.lit })),
      glimmers: glimmered,
      nights,
      due,
    }),

    destroy() {
      set.destroy();
      pool.destroy();
      ribbons.destroy();
      glows.destroy();
      dashes.destroy();
      rings.destroy();
      outlines.destroy();
      rising.destroy();
      audio.close();
    },
  };
}

/**
 * The toy's sounds, made on the spot with Web Audio: a deep thump, a falling sine and a burst of
 * low noise as loud as `gain`, and a whoosh. The context starts on the first, after the player has
 * pressed a key.
 */
function thumper() {
  let context: AudioContext | undefined;
  let hiss: AudioBuffer | undefined;
  /** The context, started, or none where there is no Web Audio, as on dawn.node. */
  const started = () => {
    if (typeof AudioContext === 'undefined') return undefined;
    context ??= new AudioContext();
    void context.resume();
    return context;
  };
  return {
    /**
     * A rush of air past the ears: a band of noise sweeping up and dying in under half a second,
     * higher and louder at a `pitch` from 0 to 1.
     */
    whoosh(pitch: number) {
      const context = started();
      if (!context) return;
      const now = context.currentTime;
      if (!hiss) {
        hiss = context.createBuffer(1, context.sampleRate * 0.6, context.sampleRate);
        const data = hiss.getChannelData(0);
        for (let n = 0; n < data.length; n++) data[n] = Math.random() * 2 - 1;
      }
      const level = context.createGain();
      level.gain.setValueAtTime(0, now);
      level.gain.linearRampToValueAtTime(0.25 + 0.2 * pitch, now + 0.06);
      level.gain.exponentialRampToValueAtTime(0.001, now + 0.5);
      level.connect(context.destination);
      const band = context.createBiquadFilter();
      band.type = 'bandpass';
      band.Q.value = 1.4;
      band.frequency.setValueAtTime(300 + 200 * pitch, now);
      band.frequency.exponentialRampToValueAtTime(1400 + 1400 * pitch, now + 0.18);
      band.frequency.exponentialRampToValueAtTime(500, now + 0.5);
      const noise = context.createBufferSource();
      noise.buffer = hiss;
      noise.connect(band).connect(level);
      noise.start(now);
    },
    thump(gain: number) {
      const context = started();
      if (!context) return;
      const now = context.currentTime;
      const level = context.createGain();
      level.gain.setValueAtTime(0, now);
      level.gain.linearRampToValueAtTime(0.9 * gain, now + 0.02);
      level.gain.exponentialRampToValueAtTime(0.001, now + 2.2);
      level.connect(context.destination);
      const tone = context.createOscillator();
      tone.frequency.setValueAtTime(70, now);
      tone.frequency.exponentialRampToValueAtTime(28, now + 1.2);
      tone.connect(level);
      tone.start(now);
      tone.stop(now + 2.3);
      const samples = context.createBuffer(1, context.sampleRate * 2, context.sampleRate);
      const data = samples.getChannelData(0);
      for (let n = 0; n < data.length; n++) data[n] = (Math.random() * 2 - 1) * Math.exp(-n / (context.sampleRate * 0.5));
      const noise = context.createBufferSource();
      noise.buffer = samples;
      const low = context.createBiquadFilter();
      low.type = 'lowpass';
      low.frequency.value = 180;
      noise.connect(low).connect(level);
      noise.start(now);
    },
    close() {
      void context?.close();
    },
  };
}

/**
 * Rings of light spreading over the land from a point and fading, each over `landAt`: a stand-in for
 * the land waking round a monument as it rises.
 */
function ringsOf(root: TgpuRoot, landAt: (x: number, z: number) => number) {
  const set = lines.create(root, { capacity: MONUMENTS, length: ROUND, closed: true, units: 'points', blend: 'add', shade: glowing, label: 'monument rings' });
  const positions = new Float32Array(ROUND * 3);
  let going: { at: V3; start: number }[] = [];
  let time = 0;
  return {
    drawing: set.drawing,
    start(at: V3) {
      going.push({ at, start: time });
      going = going.slice(-MONUMENTS);
    },
    update(dt: number) {
      time += dt;
      going = going.filter((ring) => time - ring.start < RING.lasts);
      going.forEach(({ at, start }, n) => {
        const t = (time - start) / RING.lasts;
        const radius = RING.radius * (1 - (1 - t) ** 3);
        for (let k = 0; k < ROUND; k++) {
          const angle = (k / ROUND) * Math.PI * 2;
          const [x, z] = [at[0] + Math.cos(angle) * radius, at[2] + Math.sin(angle) * radius];
          positions.set([x, landAt(x, z) + 1.5, z], k * 3);
        }
        const fade = (1 - t) ** 1.5;
        set.write(n, positions, { width: 3 + 6 * (1 - t), color: [8 * fade, 5 * fade, 1.8 * fade, 1] });
      });
      set.shown = going.length;
    },
    destroy: () => set.destroy(),
  };
}

/**
 * A monument's stamp: a stone core from `base` to `top`, with a stair of single cells round its ring
 * from the highest ground beside it to the top. `ring` gives the ground at a cell of the 11 by 11 box.
 */
/** A shape of `kind`, laid as `mode`, over the box from `min` `size` big, holding the cells `holds` picks. */
function shapeIn(min: V3, size: V3, kind: number, mode: number, holds: (x: number, y: number, z: number) => boolean): Shape {
  const [sx, sy, sz] = size;
  const bits = new Uint32Array(Math.ceil((sx * sy * sz) / 32));
  for (let ly = 0; ly < sy; ly++) {
    for (let lz = 0; lz < sz; lz++) {
      for (let lx = 0; lx < sx; lx++) {
        if (!holds(min[0] + lx, min[1] + ly, min[2] + lz)) continue;
        const bit = lx + sx * (lz + sz * ly);
        bits[bit >> 5]! |= 1 << (bit & 31);
      }
    }
  }
  return { min, size, kind, mode, bits };
}

function shapeOf(x: number, z: number, base: number, top: number, ring: (lx: number, lz: number) => number): Shape {
  const half = (BOX - 1) / 2;
  const tall = top - base;
  const bits = new Uint32Array(Math.ceil((BOX * BOX * tall) / 32));
  const mark = (lx: number, y: number, lz: number) => {
    const bit = lx + BOX * (lz + BOX * (y - base));
    bits[bit >> 5]! |= 1 << (bit & 31);
  };
  const inset = (BOX - CORE) / 2;
  for (let y = base; y < top; y++) for (let lz = inset; lz < BOX - inset; lz++) for (let lx = inset; lx < BOX - inset; lx++) mark(lx, y, lz);
  // The ring of cells around the core, in order round it
  const around: [number, number][] = [];
  for (let n = 0; n < BOX - 1; n++) around.push([n, 0]);
  for (let n = 0; n < BOX - 1; n++) around.push([BOX - 1, n]);
  for (let n = BOX - 1; n > 0; n--) around.push([n, BOX - 1]);
  for (let n = BOX - 1; n > 0; n--) around.push([0, n]);
  let first = 0;
  around.forEach(([lx, lz], n) => {
    if (ring(lx, lz) > ring(...around[first]!)) first = n;
  });
  const foot = Math.max(base, ring(...around[first]!));
  for (let step = 0; foot + step < top; step++) {
    const [lx, lz] = around[(first + step) % around.length]!;
    mark(lx, foot + step, lz);
  }
  return { min: [x - half, base, z - half], size: [BOX, tall, BOX], kind: Kind.stone, mode: Mode.all, bits };
}
