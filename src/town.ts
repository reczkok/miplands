import type { TgpuRoot } from 'typegpu';
import { Mode, type Blocks, type Shape } from './blocks.ts';
import { barky, built, Kind, SEA, woody } from './cells.ts';
import * as civicOf from './civic.ts';
import { billOf, Field, give, GROWS, HARVEST, MATERIALS, neededBy, roomIn, store, take, type Bill, type Material, type Store } from './economy.ts';
import type { Effects } from './effects.ts';
import { smokes } from './households.ts';
import { looks } from './look.ts';
import * as buildings from './buildings.ts';
import { boxShape, cellOf, columnKey, coursesOf, dwelt, houseOf, localOf, mark, middleOf, riseOf, STOREY, STYLES, wades, type House, type Plot, type Use } from './houses.ts';
import { SEED } from './land.ts';
import * as peopleOf from './people.ts';
import * as propsOf from './props.ts';
import type { Crop, Pile } from './props.ts';
import type { Terrain } from './terrain.ts';
import * as walkersOf from './walkers.ts';
import { wayBetween, type Point } from './ways.ts';

/**
 * A grey-box toy behind `?light&town`: a hamlet near the first monument, on a shore or a shelf, with
 * a hearth at its middle and a fixed footprint round it. It starts as a few houses, block edits
 * from the grammar in `houses.ts`, and grows: while there is a free plot on its land a walk from
 * the hearth, its builders raise a house there course by course through the day, and each new
 * house brings more people; when its land is full, houses take an upper floor. Where the only free
 * plot lies up a cliff, the builders wait at its foot until the player cuts a way up.
 *
 * The town takes what it builds with from its own land, a unit carried at a time: woodcutters fell
 * the trees round it, leaving stumps, and carry the logs to the woodpile; a mason cuts a bench
 * into the nearest outcrop of stone and stacks the stones on its rim for a carrier to bring in;
 * on a shore reed is cut for thatch and fish caught; farmers work the fields at its edge. Its
 * stores' piles by the hearth show what it holds. Carriers bring a house's logs, stones and reed
 * from the stores to its site, and its builders lay a course only once what it needs is there:
 * an empty pile, waiting carriers and idle builders show a stall. Worn paths join the doors, the
 * hearth, the stores, the work and the shore; each lived-in house sends up smoke.
 */

type V3 = [number, number, number];

/** The town's land round its hearth, the band its first houses stand in, and how many there are. */
const FOOTPRINT = 48;
const FIRST = [9, 22] as const;
const STARTING = 4;
/** How far from the first monument the hearth may lie, and the grid the search steps over. */
const AWAY = [50, 200] as const;
const SEARCH = 6;
/** The gap kept between plots, and the trees kept off one. */
const GAP = 3;
const TREES_OFF = 4;
/** How far a plot keeps off the worn paths, so the streets stay open as the town grows. */
const PATHS_OFF = 2;
/** The hearth's square, and the water a shore town wants within reach. */
const SQUARE = 4;
const SHORE = [24, 80] as const;
/** People at the start, those each new house brings, and the most there are rows for. */
const PEOPLE = 10;
const PER_HOUSE = 2;
const MOST = 32;
/** A course's work in builder-seconds, and the hours builders work. */
const COURSE = 32;
/** The units a carrier takes to a site, or a hauler from the quarry, a trip. */
const CARRIED = 3;
const WORKDAY = [7, 18.5] as const;
/** How often the town looks for its next plot or a way up to it, and how many people it sets walking a frame. */
const THINK = 1;
const TASKS_A_FRAME = 4;
/** The trade that brings in each material, which a carrier with none to carry takes up a while. */
const PRODUCERS = { logs: 'wood', reed: 'reed', stone: 'mason' } as const;
/** Seconds between looks for work by those whose trade had none. */
const IDLE_RECHECK = 15;
/** How far from the hearth the town fells trees and cuts stone, and the logs a felled tree gives. */
const TREES_WITHIN = 112;
const STONE_WITHIN = 110;
const LOGS_A_TREE = 10;
/** Split logs a woodcutter carries home a trip. */
const LOGS_A_TRIP = 2;
/** How far round a plot, a common building and a lane the trees are cleared, in cells. */
const CLEAR = { plot: 5, civic: 3, lane: 2 } as const;
/** How high over the land a clearing's hanging leaves are looked for, the most cells a loose cluster has, and the seconds after a sweep they are. */
const CANOPY = 24;
const CLUSTER = 600;
const PRUNE_AFTER = 3;
/** How far from the hearth a walk may go: across the town, and out to the work beyond it. */
const ACROSS = FOOTPRINT + 24;
const OUT = 118;
/** Game hours a store stays empty before another hand takes up an axe, sickle or pick, the most hands a store calls, and the stock that counts as empty and as filled again. */
const EMPTY_FOR = 12;
const HANDS = 3;
const EMPTY = [2, 6] as const;
/** Seconds of work: to fell a tree, to cut a log from it, to cut a stone, a sheaf, a catch, to work a field and to cut a basket. */
const WORK = { fell: 24, log: 3, stone: 5, reed: 5, fish: 22, field: 12, harvest: 6 } as const;
/** The quarry: its bench's size across and along, and how deep it is cut below its low side. */
const BENCH = [3, 4] as const;
const DEEP = 2;
/** The turf and soil over the rock, in cells. */
const SOIL = 4;
/** How often a town without stone looks for some laid bare, in seconds. */
const SEEK_STONE = 20;
/** Each store's room, and what the town starts with. */
const ROOM = { logs: 24, stone: 18, reed: 16, food: 16, rim: 8 } as const;
const START = { logs: 16, stone: 8, reed: 8, food: 8 } as const;
/** The fields: how many, their size, and how far out they lie. */
const FIELDS = 2;
const FIELD = [4, 6] as const;
const FIELDS_OUT = [26, 44] as const;
/**
 * A day's turns, in game hours, each spread over its span by a person's draw, and bed by their
 * house's: waking, out to work, the midday meal for a third of the workers, home from work, the
 * end of the gathering at the hearth, and bed.
 */
const TURNS = { wake: [5.3, 6.2], out: [6.5, 7.6], meal: [11.4, 13.2], back: [18.3, 19.4], gathered: [19.8, 21.6], bed: [21.2, 23.9] } as const;
/** How long a midday meal takes, and the share of people who stay at the hearth after work. */
const MEAL = 0.7;
const GATHER = 0.7;
/** Every few days a market day, its stalls kept on the square through its hours by the first few people; each visitor's turn at them. */
const MARKET_EVERY = 3;
const MARKET = [8, 15] as const;
const STALLS = 3;
const VISIT = 1.2;
/** The meal times a lived-in house's chimney smokes harder at: breakfast and supper. */
const MEALS = [
  [5.3, 7.6],
  [18.3, 20.6],
] as const;
/** How often a chimney puffs, in seconds, and the steady drift of smoke in cells a second. */
const PUFF = 0.15;
/** The lived-in houses a town has when it sinks a well and paves its square, raises a shrine at the monument, sets up a workshop and builds a granary. */
const CIVIC_AT: [civicOf.Civic | 'workshop', number][] = [
  ['well', 8],
  ['shrine', 10],
  ['workshop', 12],
  ['granary', 16],
];
/** Builder-seconds a common building's layer takes. */
const LAYER = 26;
/** How far above or below the hearth a common building's ground may lie. */
const CIVIC_LEVEL = 6;
/** How near a store's spot or a stall a common building may come. */
const STORE_CLEAR = 5.5;
/** Game hours the builders wait for a common building's stock before building a house meanwhile. */
const WAIT_FOR_WORKS = 8;
/** The stone a town keeps in store to spare before it rebuilds a timber house in stone, the houses it has first, and game hours between rebuilds. */
const SPARE_STONE = 12;
const REBUILD_AT = 9;
const REBUILD_EVERY = 30;
/** How near a doorway someone opens its door, in cells, and how fast it swings, in radians a second. */
const DOOR_NEAR = 1.5;
const DOOR_SWING = 3.2;
const DOOR_OPEN = 1.5;
/** Where the people round the fire sit: an arc open downwind, away from the smoke, its half-width in radians. */
const GATHER_ARC = 2.2;
/** The hours the day's visitor to the shrine is gone, there and back. */
const SHRINE = [8.5, 15.5] as const;
const DRIFT = [0.6, 0.2] as const;

export interface Needs {
  blocks: Blocks;
  terrain: Pick<Terrain, 'landAt' | 'treeAt' | 'surfaceAt' | 'fell'>;
  effects: Effects;
  /** The first monument's column, once it stands. */
  monument: () => { x: number; z: number } | undefined;
  /** Puts a kind into a cell as the game does, so a lamp lights. */
  put: (x: number, y: number, z: number, kind: number) => void;
  /** Fells the tree a woody cell belongs to, as the game does. */
  fell: (x: number, y: number, z: number) => void;
  /** How brightly the windows are lit, from 0 by day to 1 after dusk. */
  dusk: () => number;
  /** The hour of the day. */
  hour: () => number;
  /** Whether walkers keep out of a column, as a yard's fence or the well takes it. Default none. */
  keepOut?: (x: number, z: number) => boolean;
  /** Where to lay the hearth, as a shot does to found a town at a chosen site; else near the first monument. */
  at?: () => { x: number; z: number } | undefined;
}

export interface Options {
  /** Kenney's characters, split into their parts. */
  characters: peopleOf.Characters;
  /** The use of the town's `n`th building, as a shot sets a hamlet's; dwellings of the land's kinds by default. */
  uses?: (n: number) => Use;
}

/** What a person is about: abed, up at home before work, at work, at the midday meal or the market, keeping a stall, at the hearth after work, home for the evening, out with a lantern, or gone to the shrine. */
type Phase = 'asleep' | 'up' | 'work' | 'meal' | 'market' | 'stall' | 'gather' | 'home' | 'errand' | 'shrine';

/** A draw spread over a span. */
const within = ([a, b]: readonly [number, number], t: number) => a + (b - a) * t;
/** A house's own draw, from its plot's place, so it keeps it through an upgrade. */
const drawOf = (house: House) => ((((house.plot.x * 73856093) ^ (house.plot.z * 19349663)) >>> 0) % 997) / 997;

interface Site {
  house: House;
  upgrade: boolean;
  /** For a house rebuilt in stone, the windows its old walls keep until the new courses reach them, shuttered. */
  shuttered?: House['windows'];
  /** Where its builders wait while no walk reaches it. */
  foot?: Point;
  /** Its courses, in quarters, as last laid into the blocks. */
  laid: number;
  /** What it takes, what has reached it and what is on the way, and the piles by it that show what waits there. */
  bill: Bill;
  delivered: Bill;
  coming: Bill;
  piles: Partial<Record<Material, Pile>>;
}

/** A tree the town fells: its trunk's column, whether it still stands, and the logs left by its stump. */
interface Tree {
  x: number;
  z: number;
  standing: boolean;
  left: number;
  /** Its logs lying by the stump once felled, and where. */
  logs?: Pile;
  logsAt?: Point;
  /** Who works it, or undefined. */
  by?: number;
}

/** A common building going up: its plan, its layers laid and the work done on the next. */
interface Works {
  planned: civicOf.Planned;
  laid: number;
  done: number;
}

/** A field at the town's edge: its cells, its crop, where it is in its round and since when. */
interface Plantation {
  cells: V3[];
  middle: Point;
  /** Where its farmer stands, on its edge towards the hearth. */
  edge: Point;
  crop: Crop;
  stage: number;
  since: number;
  baskets: number;
}

/** A bench cut into stone: the cells left to cut, top first, where the mason stands, where stones are left and taken, and the cells their stack stands on beyond. */
interface Quarry {
  cells: V3[];
  middle: Point;
  stand: Point;
  rim: Store;
  rimAt: Point;
  heap: Point[];
}

type Role = 'build' | 'carry' | 'wood' | 'mason' | 'haul' | 'reed' | 'fish' | 'farm' | 'water' | 'craft' | 'errand' | 'hearth';

/** A small seeded generator, for the town's layout. */
function seeded(seed: number) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function create(root: TgpuRoot, needs: Needs, options: Options) {
  const { blocks, terrain, effects } = needs;
  const random = seeded(Math.imul(Math.round(SEED.x), 0x9e3779b1) ^ Math.round(SEED.y));
  const pick = <T>(items: readonly T[]) => items[Math.floor(random() * items.length)]!;
  const people = peopleOf.create(root, MOST, options.characters);
  const walkers = walkersOf.create(random);
  const props = propsOf.create(root);
  /** The ground the volume last showed at each column, which walks keep to when the eye is far off. */
  const seen = new Map<number, number>();
  /** The ground at a column: the volume's where it holds it, else as it last held it, else the finest map's. */
  const groundAt = (x: number, z: number) => {
    const key = columnKey(x, z);
    if (!blocks.holds(x, z)) return seen.get(key) ?? terrain.landAt(x, z) ?? 0;
    const ground = blocks.ground(x, z);
    seen.set(key, ground);
    return ground;
  };
  /** Where someone stands in a column near the height `from`: the floor nearest it with two cells of air over it, under any eaves. */
  const standOn = (x: number, z: number, from: number) => {
    if (!blocks.holds(x, z)) return terrain.landAt(x, z) ?? from;
    const solid = (y: number) => blocks.get(x, y, z) !== Kind.air;
    let best = blocks.ground(x, z);
    for (let y = Math.round(from) + 6; y > from - 8; y--) if (solid(y - 1) && !solid(y) && !solid(y + 1) && Math.abs(y - from) < Math.abs(best - from)) best = y;
    return best;
  };

  let town: ReturnType<typeof plan> | undefined;
  let site: Site | undefined;
  /** The land the town may build on, as a shot limits it to stage a stall; all its footprint by default. */
  let allowed: ((x: number, z: number) => boolean) | undefined;
  let growing = true;
  let far = true;
  /** What each person is about by the hour, as last tasked, and their draws for the day's turns. */
  const phases: Phase[] = [];
  const turns: number[][] = [];
  /** Days since the town was laid, counted as the hour wraps, and whether this one is a market day. */
  let days = 0;
  let marketDay = false;
  /** Where the market's stalls stand, and which are up. */
  let stallsAt: { at: V3; face: Point }[] = [];
  /** Each lived-in house's chimney's next puff. */
  const puffs = new Map<House, number>();
  let thinkIn = 0;
  let seekIn = SEEK_STONE;
  /** Whether the site's builders wait for what the next course takes. */
  let stalled = false;
  let puffIn = 0;
  /** People whose trade had nothing for them, and the seconds until they look again. */
  const idle = new Set<number>();
  let idleIn = 0;
  let forgeIn = 0;
  let night: boolean | undefined;
  let time = 0;
  /** People waiting for a task, a few set walking each frame. */
  const pending = new Set<number>();
  /** The columns the paths are worn into. */
  const trodden = new Set<number>();
  /** Each plot's ground as it was before its house, so footings and floor stay put as the house grows. */
  const grounds = new Map<Plot, Map<number, number>>();
  /** The town's stores by the hearth, once it is laid. */
  let stores: Record<Material | 'food', Store> | undefined;
  /** The trees round the town it may fell, nearest the woodpile first, and those felled where the volume did not yet hold them. */
  let trees: Tree[] = [];
  const unfelled: Tree[] = [];
  /** The fields at its edge, its quarry, and where reed is cut and fish caught on its shore. */
  const fields: Plantation[] = [];
  let quarry: Quarry | undefined;
  let reedAt: Point | undefined;
  let fishAt: Point | undefined;
  /** Game hours since the town was laid, for its fields' growth, and the hour last seen. */
  let hours = 0;
  let hourWas: number | undefined;
  /** How many fell trees and cut reed, and the game hours the woodpile and the reed rack have stood empty. */
  const hands = { wood: 1, reed: 1, mason: 1 };
  const emptyFor = { logs: 0, reed: 0, stone: 0 };
  /** The common building going up, those standing, and the store the granary holds the harvest in once it stands. */
  let works: Works | undefined;
  const civics: civicOf.Planned[] = [];
  let granary: Store | undefined;
  /** Each plot's roof where it differs from the town's, as a house rebuilt in stone and tile has; and when the last rebuild began. */
  const roofOf = (plot: Plot) => plot.roof ?? town!.roof;
  let rebuiltAt = -Infinity;
  const rebuilt: Plot[] = [];
  /** How far each house's door stands open. */
  const doors = new Map<House, number>();

  /** The best hearth near the first monument: dry, gentle ground with few trees, near the shore. */
  function hearthNear(mx: number, mz: number) {
    let best: { x: number; z: number; score: number } | undefined;
    for (let dz = -AWAY[1]; dz <= AWAY[1]; dz += SEARCH) {
      for (let dx = -AWAY[1]; dx <= AWAY[1]; dx += SEARCH) {
        const away = Math.hypot(dx, dz);
        if (away < AWAY[0] || away > AWAY[1]) continue;
        const [x, z] = [mx + dx, mz + dz];
        const score = scoreAt(x, z, away);
        if (score !== undefined && (!best || score > best.score)) best = { x, z, score };
      }
    }
    return best;
  }

  /** How good a hearth a column makes, or undefined where the land is unknown, wet or broken. */
  function scoreAt(x: number, z: number, away: number) {
    const heights: number[] = [];
    let trees = 0;
    const reach = 36;
    for (let dz = -reach; dz <= reach; dz += 3) {
      for (let dx = -reach; dx <= reach; dx += 3) {
        const out = Math.hypot(dx, dz);
        if (out > reach) continue;
        const h = terrain.landAt(x + dx, z + dz);
        if (h === undefined) return undefined;
        if (h <= SEA && out < reach - 8) return undefined;
        if (h > SEA) heights.push(h);
        if (terrain.treeAt(x + dx, z + dz)) trees++;
      }
    }
    const mean = heights.reduce((a, b) => a + b, 0) / heights.length;
    const spread = Math.sqrt(heights.reduce((a, b) => a + (b - mean) ** 2, 0) / heights.length);
    if (spread > 6) return undefined;
    const shore = shoreFrom(x, z);
    return -spread * 1.5 - trees * 0.12 - Math.abs(away - 110) * 0.01 + (shore ? 4 - shore.away * 0.02 : 0);
  }

  /** The nearest water a walk from a point, along sixteen bearings. */
  function shoreFrom(x: number, z: number, from: number = SHORE[0]) {
    let best: { x: number; z: number; away: number } | undefined;
    for (let n = 0; n < 16; n++) {
      const [ux, uz] = [Math.cos((n / 16) * Math.PI * 2), Math.sin((n / 16) * Math.PI * 2)];
      for (let out = from; out <= SHORE[1] && (!best || out < best.away); out += 2) {
        const h = terrain.landAt(Math.round(x + ux * out), Math.round(z + uz * out));
        if (h === undefined) break;
        if (h <= SEA) {
          best = { x: Math.round(x + ux * out), z: Math.round(z + uz * out), away: out };
          break;
        }
      }
    }
    return best;
  }

  /** A plot for the town's next building whose middle lies near a point, its door towards the hearth, fitted to the land there. */
  function plotAt(cx: number, cz: number, hx: number, hz: number): Plot {
    const n = (town?.houses.length ?? 0) + (site && !site.upgrade ? 1 : 0);
    const use = options.uses?.(n) ?? pick<Use>(['cottage', 'cottage', 'cottage', 'hall', 'longhouse', 'workroom']);
    // Without stone in reach the town builds of wood alone
    return buildings.plan(use, { x: cx, z: cz, toward: [hx, hz], land, materials: { stone: quarry !== undefined }, neighbours: town?.houses.map((house) => house.plot) }, random);
  }
  /** The land as plans read it. */
  const land: buildings.Land = { ground: (x, z) => groundAt(x, z), surface: (x, z) => terrain.surfaceAt(x, z)?.kind, tree: (x, z) => terrain.treeAt(x, z) === true };
  /**
   * With the `yards` look, a plot turned about its middle so its front and door face where the walk
   * from the hearth actually comes to it, rather than the hearth's bearing.
   */
  function toRoute(plot: Plot): Plot {
    if (!looks('yards') || plot.base || plot.use === 'boatshed') return plot;
    const t = town!;
    const [mx, mz] = middleOf(plot);
    const way = walk(hearthSide(cellAt(mx, mz)), cellAt(mx, mz), Math.max(plot.width, plot.depth) / 2 + 2.5);
    const [ex, ez] = way.line.at(-1) ?? [t.hearth[0], t.hearth[2]];
    const [tx, tz] = [ex - mx, ez - mz];
    const facing = (Math.abs(tx) > Math.abs(tz) ? (tx > 0 ? 1 : 3) : tz > 0 ? 2 : 0) as Plot['facing'];
    const swapped = facing % 2 !== plot.facing % 2;
    const turned: Plot = { ...plot, facing, width: swapped ? plot.depth : plot.width, depth: swapped ? plot.width : plot.depth, x: 0, z: 0 };
    const [nx, nz] = middleOf(turned);
    turned.x = Math.round(mx - nx);
    turned.z = Math.round(mz - nz);
    let best = Infinity;
    for (let u = 1; u < turned.width - 1; u++) {
      const [x, z] = cellOf(turned, u, -1);
      const away = Math.hypot(x + 0.5 - ex, z + 0.5 - ez);
      if (away < best) [best, turned.door] = [away, u];
    }
    turned.chimney = Math.min(turned.chimney, turned.width - 2);
    return turned;
  }
  /** Whether a plot stands on the town's dry land, gentle enough to step, clear of trees, the hearth and other plots. */
  function fits(plot: Plot, taken: Set<number>, hx: number, hz: number) {
    let [low, high] = [Infinity, -Infinity];
    for (let v = -TREES_OFF; v < plot.depth + TREES_OFF; v++) {
      for (let u = -TREES_OFF; u < plot.width + TREES_OFF; u++) {
        const [x, z] = cellOf(plot, u, v);
        if (terrain.treeAt(x, z)) return false;
        const near = u >= -GAP && v >= -GAP && u < plot.width + GAP && v < plot.depth + GAP;
        if (!near) continue;
        if (taken.has(columnKey(x, z))) return false;
        if (Math.hypot(x + 0.5 - hx, z + 0.5 - hz) < SQUARE + 3 || Math.hypot(x + 0.5 - hx, z + 0.5 - hz) > FOOTPRINT) return false;
        const inside = u >= 0 && v >= 0 && u < plot.width && v < plot.depth;
        if (u >= -PATHS_OFF && v >= -PATHS_OFF && u < plot.width + PATHS_OFF && v < plot.depth + PATHS_OFF && trodden.has(columnKey(x, z))) return false;
        const h = groundAt(x, z);
        // A boat shed or a house on stilts may reach into shallow water behind its front
        if (h <= SEA + 1 && !(wades(plot) && v > 0 && h >= SEA - 4)) return false;
        if (inside && allowed && !allowed(x, z)) return false;
        if (inside && h > SEA) [low, high] = [Math.min(low, h), Math.max(high, h)];
      }
    }
    return high - low <= riseOf(plot);
  }

  /** A plot's ground as it lies now, kept for its house. */
  function groundOf(plot: Plot) {
    let kept = grounds.get(plot);
    if (!kept) {
      kept = new Map();
      for (let v = -3; v < plot.depth + 3; v++) {
        for (let u = -3; u < plot.width + 3; u++) {
          const [x, z] = cellOf(plot, u, v);
          kept.set(columnKey(x, z), groundAt(x, z));
        }
      }
      grounds.set(plot, kept);
    }
    const map = kept;
    return (x: number, z: number) => map.get(columnKey(x, z)) ?? groundAt(x, z);
  }

  /**
   * Lays the town out round a hearth: its stores just off the square, the woodpile away from the
   * shore and the others round from it, clear of the way to the water; with its houses to come.
   */
  function plan(hx: number, hz: number) {
    const taken = new Set<number>();
    const houses: House[] = [];
    const roof = roofAt(hx, hz);
    const shore = shoreFrom(hx, hz);
    const hearth: V3 = [hx + 0.5, groundAt(hx, hz), hz + 0.5];
    const away = shore ? Math.atan2(hz - shore.z, hx - shore.x) : 0;
    const spotAt = (turn: number) => {
      const [ux, uz] = [Math.cos(away + turn), Math.sin(away + turn)];
      const at: V3 = [Math.round(hx + ux * (SQUARE + 2.5)), 0, Math.round(hz + uz * (SQUARE + 2.5))];
      at[1] = groundAt(at[0], at[2]);
      return { at, alongX: Math.abs(uz) > Math.abs(ux) };
    };
    const spots = { logs: spotAt(0), stone: spotAt(1.25), reed: spotAt(-1.25), food: spotAt(2.3) };
    return { hearth, houses, shore, pile: spots.logs.at, spots, roof, taken, shoreWay: [] as Point[] };
  }

  /** The first few houses round the hearth, off the paths worn so far. */
  function firstHouses() {
    const t = town!;
    const [hx, hz] = [t.hearth[0], t.hearth[2]];
    for (let tries = 0; tries < 3000 && t.houses.length < STARTING; tries++) {
      const angle = random() * Math.PI * 2;
      const out = FIRST[0] + Math.sqrt(random()) * (FIRST[1] - FIRST[0]);
      const placed = plotAt(hx + Math.cos(angle) * out, hz + Math.sin(angle) * out, hx, hz);
      if (!fits(placed, t.taken, hx, hz)) continue;
      const plot = toRoute(placed);
      if (plot !== placed && !fits(plot, t.taken, hx, hz)) continue;
      const house = houseOf(plot, groundOf(plot), t.roof);
      t.houses.push(house);
      for (const key of house.columns) t.taken.add(key);
    }
  }

  /** The roof of the style the land round a hearth gives, as its buildings' plans read it. */
  const roofAt = (x: number, z: number) => STYLES[buildings.styleAt(land, x, z)].roof;

  // Walking: round houses and a cell about them, the site's scaffold, the woodpile, the fire, trees and water
  const heightAt = (x: number, z: number) => groundAt(x, z);
  const wet = (x: number, z: number) => groundAt(x, z) <= SEA;
  /** The columns no one walks through, as the houses, the site, the fire and the woodpile stand now. */
  const fence = new Set<number>();
  function refence() {
    const t = town!;
    fence.clear();
    for (const house of [...t.houses, ...(site && !site.foot ? [site.house] : [])]) {
      const margin = house === site?.house ? 2 : 1;
      for (let v = -margin; v < house.plot.depth + margin; v++) for (let u = -margin; u < house.plot.width + margin; u++) fence.add(columnKey(...cellOf(house.plot, u, v)));
      // Its door is a way in
      if (house !== site?.house) fence.delete(columnKey(...doorCell(house)));
    }
    for (const [x, z] of [hearthCell(), ...Object.values(t.spots).map(({ at }) => [at[0], at[2]])]) for (let dz = -1; dz <= 1; dz++) for (let dx = -1; dx <= 1; dx++) fence.add(columnKey(x! + dx, z! + dz));
    for (const field of fields) for (const [x, , z] of field.cells) fence.add(columnKey(x, z));
    for (const planned of [...civics, ...(works ? [works.planned] : [])]) for (const key of planned.columns) fence.add(key);
    for (const { at, face } of stallsAt) {
      const [ux, uz] = [Math.sign(at[0] - face[0]) * Math.min(1, Math.abs(at[0] - face[0])), Math.sign(at[2] - face[1]) * Math.min(1, Math.abs(at[2] - face[1]))];
      for (const s of [-1, 0, 1]) fence.add(columnKey(...cellAt(at[0] - uz * s, at[2] + ux * s)));
    }
    if (quarry) {
      for (const [x, , z] of quarry.cells) fence.add(columnKey(x, z));
      for (const cell of quarry.heap) fence.add(columnKey(...cell));
    }
  }
  const blocked = (x: number, z: number) => fence.has(columnKey(x, z)) || wet(x, z) || terrain.treeAt(x, z) === true || needs.keepOut?.(x, z) === true;
  /** The walk from a cell to another, or towards it as far as one goes. */
  function walk(from: Point, to: Point, near = 0) {
    const t = town!;
    const arrived = (x: number, z: number) => Math.hypot(x - to[0], z - to[1]) <= near;
    const [hx, hz] = [Math.floor(t.hearth[0]), Math.floor(t.hearth[2])];
    // Walks within the town search its land alone; those out to the work search the wider land
    const across = Math.max(Math.abs(from[0] - hx), Math.abs(from[1] - hz), Math.abs(to[0] - hx), Math.abs(to[1] - hz)) < ACROSS - 2;
    return wayBetween(from, arrived, to, [hx, hz], across ? ACROSS : OUT, heightAt, blocked);
  }
  const cellAt = (x: number, z: number): Point => [Math.floor(x), Math.floor(z)];
  const hearthCell = () => cellAt(town!.hearth[0], town!.hearth[2]);
  /** The cell on the hearth's square, past the fire, on the side towards a cell; where walks from the hearth start. */
  const hearthSide = (toward: Point): Point => {
    const [hx, hz] = hearthCell();
    const length = Math.hypot(toward[0] - hx, toward[1] - hz) || 1;
    return [hx + Math.round(((toward[0] - hx) / length) * 2.4), hz + Math.round(((toward[1] - hz) / length) * 2.4)];
  };
  /** The cell before a house's door, and the one before the middle of its front, two out. */
  const doorCell = (house: House) => cellAt(house.door[0], house.door[2]);
  const frontOf = (house: House) => cellOf(house.plot, Math.floor(house.plot.width / 2), -3);

  /** The paths worn into the turf along walks, wider near the hearth. */
  function worn(lines: readonly (readonly Point[])[]): Shape[] {
    const t = town!;
    const cells = new Map<number, V3>();
    const wear = (x: number, z: number) => {
      const key = columnKey(x, z);
      if (t.taken.has(key) || cells.has(key) || paved.has(key)) return;
      cells.set(key, [x, groundAt(x, z) - 1, z]);
      trodden.add(key);
    };
    for (const line of lines) {
      for (let n = 0; n < line.length; n += 3) clearRound(line[n]!, 0, CLEAR.lane);
      for (let n = 1; n < line.length; n++) {
        const [a, b] = [line[n - 1]!, line[n]!];
        const steps = Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) * 2);
        for (let k = 0; k <= steps; k++) {
          const [x, z] = [a[0] + ((b[0] - a[0]) * k) / steps, a[1] + ((b[1] - a[1]) * k) / steps];
          const near = Math.hypot(x - t.hearth[0], z - t.hearth[2]);
          const half = near < 14 ? 1 : random() < 0.35 ? 0.9 : 0.5;
          for (let dz = -1; dz <= 1; dz++) for (let dx = -1; dx <= 1; dx++) if (Math.hypot(dx, dz) <= half) wear(Math.floor(x) + dx, Math.floor(z) + dz);
        }
      }
    }
    const shape = shapeOver([...cells.values()], Kind.path, Mode.coat);
    return shape ? [shape] : [];
  }

  /** One shape marking cells, over their box. */
  function shapeOver(cells: V3[], kind: number, mode: number) {
    if (!cells.length) return undefined;
    const min: V3 = [Math.min(...cells.map((c) => c[0])), Math.min(...cells.map((c) => c[1])), Math.min(...cells.map((c) => c[2]))];
    const size: V3 = [Math.max(...cells.map((c) => c[0])) - min[0] + 1, Math.max(...cells.map((c) => c[1])) - min[1] + 1, Math.max(...cells.map((c) => c[2])) - min[2] + 1];
    const shape = boxShape(min, size, kind, mode);
    for (const cell of cells) mark(shape, ...cell);
    return shape;
  }

  /** The hearth's square of trodden earth and the ring of stones round its sunken coals. */
  function square(): Shape[] {
    const t = town!;
    const [hx, hz] = hearthCell();
    const cells: V3[] = [];
    for (let dz = -SQUARE; dz <= SQUARE; dz++) for (let dx = -SQUARE; dx <= SQUARE; dx++) if (Math.hypot(dx, dz) <= SQUARE + 0.3) cells.push([hx + dx, groundAt(hx + dx, hz + dz) - 1, hz + dz]);
    const ground = Math.floor(t.hearth[1]);
    const ring = boxShape([hx - 1, ground, hz - 1], [3, 1, 3], Kind.stone);
    for (let dz = -1; dz <= 1; dz++) for (let dx = -1; dx <= 1; dx++) if (dx || dz) mark(ring, hx + dx, ground, hz + dz);
    return [shapeOver(cells, Kind.path, Mode.coat)!, ring];
  }

  /** Cobbles the square out to `radius`, round the fire's ring and off the plots, where its ground lies level with the hearth's. */
  const paved = new Set<number>();
  function pave(radius: number): Shape[] {
    const t = town!;
    const [hx, hz] = hearthCell();
    const cells: V3[] = [];
    const solid = new Set([...t.houses, ...civics].flatMap((built) => [...built.columns]));
    for (let dz = -Math.ceil(radius); dz <= radius; dz++) {
      for (let dx = -Math.ceil(radius); dx <= radius; dx++) {
        const [x, z] = [hx + dx, hz + dz];
        const key = columnKey(x, z);
        if (Math.hypot(dx, dz) > radius + 0.3 || (Math.abs(dx) <= 1 && Math.abs(dz) <= 1) || solid.has(key) || Math.abs(groundAt(x, z) - t.hearth[1]) > 1) continue;
        cells.push([x, groundAt(x, z) - 1, z]);
        paved.add(key);
      }
    }
    const shape = shapeOver(cells, Kind.cobble, Mode.coat);
    return shape ? [shape] : [];
  }

  /** The footprint of a common building whose middle lies at a point, its front towards another, as a plot. */
  function civicAt(kind: civicOf.Civic, at: Point, toward: Point) {
    const [tx, tz] = [toward[0] - at[0], toward[1] - at[1]];
    const facing = (Math.abs(tx) > Math.abs(tz) ? (tx > 0 ? 1 : 3) : tz > 0 ? 2 : 0) as Plot['facing'];
    const plot = civicOf.plotOf(kind, { x: 0, z: 0, facing, groundAt });
    const [mx, mz] = middleOf(plot);
    return civicOf.plotOf(kind, { x: Math.round(at[0] - mx), z: Math.round(at[1] - mz), facing, groundAt });
  }

  /** Whether a common building fits a plot: dry, gentle ground clear of trees, plots, the stores and stalls, its front a walk from the hearth. */
  function civicFits(plot: Plot, rise: number, paths: boolean) {
    const t = town!;
    let [low, high] = [Infinity, -Infinity];
    for (let v = -2; v <= plot.depth; v++) {
      for (let u = -1; u <= plot.width; u++) {
        const [x, z] = cellOf(plot, u, v);
        const key = columnKey(x, z);
        if (t.taken.has(key) || terrain.treeAt(x, z)) return false;
        if (u < 0 || v < 0 || u >= plot.width || v >= plot.depth) continue;
        if (fence.has(key) || (!paths && trodden.has(key)) || (allowed && !allowed(x, z))) return false;
        // Clear of the stores' piles, which run along from their spots, and of the stalls
        if ([...Object.values(t.spots), ...stallsAt].some(({ at }) => Math.hypot(at[0] - x, at[2] - z) < STORE_CLEAR)) return false;
        const h = groundAt(x, z);
        if (h <= SEA + 1) return false;
        [low, high] = [Math.min(low, h), Math.max(high, h)];
      }
    }
    if (high - low > rise || Math.abs(low - t.hearth[1]) > CIVIC_LEVEL) return false;
    const front = cellOf(plot, Math.floor(plot.width / 2), -2);
    return walk(hearthSide(front), front, 0.5).reached;
  }

  /** The first plot that fits among points round a middle at some distances, tried nearest the bearing `prefer` first. */
  function civicNear(kind: civicOf.Civic, middle: Point, radii: readonly number[], toward: (at: Point) => Point, prefer: number, rise = 1, paths = false) {
    const bearings = Array.from({ length: 32 }, (_, k) => prefer + (k % 2 ? 1 : -1) * Math.ceil(k / 2) * ((Math.PI * 2) / 32));
    for (const radius of radii) {
      for (const bearing of bearings) {
        const at: Point = [middle[0] + Math.cos(bearing) * radius, middle[1] + Math.sin(bearing) * radius];
        const plot = civicAt(kind, at, toward(at));
        if (civicFits(plot, rise, paths)) return plot;
      }
    }
    return undefined;
  }

  /**
   * Lays out the common building a town of its size has next, if it fits anywhere: a well at the
   * square's edge, a shrine before the monument, the workshop the land gives, a granary towards the
   * fields.
   */
  function placeCivic(what: civicOf.Civic | 'workshop') {
    const t = town!;
    const [hx, hz] = [t.hearth[0], t.hearth[2]];
    const hearth: Point = [hx, hz];
    const toHearth = () => hearth;
    const bearing = (to: Point) => Math.atan2(to[1] - hz, to[0] - hx);
    const site = (kind: civicOf.Civic, plot: Plot | undefined) => plot && civicOf.plan(kind, { ...plot, groundAt }, roofOf(plot), random);
    if (what === 'well') {
      const away = t.shore ? bearing([t.shore.x, t.shore.z]) + Math.PI : 0;
      return site('well', civicNear('well', hearth, [SQUARE + 2.5, SQUARE + 3.5, SQUARE + 4.5], toHearth, away + 0.6, 1, true));
    }
    if (what === 'shrine') {
      const monument = needs.monument();
      if (!monument) return undefined;
      // At the monument's foot if the town can walk there, else at the town's edge on the way to it, facing it
      const at: Point = [monument.x + 0.5, monument.z + 0.5];
      const there = civicNear('shrine', at, [5, 7, 9, 12], toHearth, Math.atan2(hz - at[1], hx - at[0]), 1, true);
      if (there) return site('shrine', there);
      const way = bearing(at);
      const out = Math.min(Math.hypot(at[0] - hx, at[1] - hz) - 8, SQUARE + 16);
      const edge: Point = [hx + Math.cos(way) * out, hz + Math.sin(way) * out];
      return site('shrine', civicNear('shrine', edge, [0, 3, 6, 9], () => at, way + Math.PI, 1, true));
    }
    if (what === 'granary') {
      const field = fields[0]?.middle ?? [hx + 20, hz];
      return site('granary', civicNear('granary', hearth, [14, 18, 22, 26], toHearth, bearing(field)));
    }
    // The workshop the land gives: a boat shed on a shore with fishing, a sawpit by standing woods, else a smithy
    if (fishAt && t.shore) {
      const water = waterBy(fishAt);
      const plot = civicNear('boatshed', fishAt, [4, 6, 8, 10], () => water, Math.atan2(fishAt[1] - water[1], fishAt[0] - water[0]), 2, true);
      if (plot) return site('boatshed', plot);
    }
    const wood = trees.find((tree) => tree.standing);
    if (wood && trees.filter((tree) => tree.standing).length >= 6) {
      const pile: Point = [t.pile[0], t.pile[2]];
      const plot = civicNear('sawpit', pile, [9, 13, 17, 21], toHearth, Math.atan2(wood.z - pile[1], wood.x - pile[0]));
      if (plot) return site('sawpit', plot);
    }
    return site('smithy', civicNear('smithy', hearth, [13, 17, 21, 25], toHearth, random() * Math.PI * 2));
  }

  /** The common building the town takes up next, its stock taken from the stores; or none due, or none yet in stock. */
  const unplaced = new Set<string>();
  let shortSince: number | undefined;
  function nextWorks(): Works | 'short' | undefined {
    const t = town!;
    const st = stores!;
    for (const [what, at] of CIVIC_AT) {
      const kinds = what === 'workshop' ? ['boatshed', 'sawpit', 'smithy'] : [what];
      if (t.houses.filter((house) => house !== site?.house).length < at || unplaced.has(what) || civics.some((planned) => kinds.includes(planned.kind))) continue;
      const planned = placeCivic(what);
      if (!planned) {
        unplaced.add(what);
        continue;
      }
      const bill = { ...civicOf.BILLS[planned.kind] };
      if (t.roof !== Kind.thatch) [bill.stone, bill.reed] = [bill.stone + bill.reed, 0];
      if (!quarry) bill.stone = 0;
      if (MATERIALS.some((m) => st[m].count < bill[m])) {
        // Short of its stock: the builders wait for it a while, then build a house meanwhile, and wait again after
        shortSince ??= hours;
        if (hours - shortSince < WAIT_FOR_WORKS) return 'short';
        shortSince = undefined;
        return undefined;
      }
      shortSince = undefined;
      for (const m of MATERIALS) for (let k = 0; k < bill[m]; k++) take(st[m]);
      for (let v = -1; v <= planned.plot.depth; v++) for (let u = -1; u <= planned.plot.width; u++) t.taken.add(columnKey(...cellOf(planned.plot, u, v)));
      clearRound(middleOf(planned.plot), Math.hypot(planned.plot.width, planned.plot.depth) / 2, CLEAR.civic);
      return { planned, laid: 0, done: 0 };
    }
    return undefined;
  }

  /** Lays a common building's next layer, and, its last laid, dresses it and puts it to use. */
  function layWorks(w: Works) {
    const cells = w.planned.layers[w.laid++]!;
    const kinds = new Map<number, V3[]>();
    for (const { at, kind } of cells) kinds.set(kind, [...(kinds.get(kind) ?? []), at]);
    const shapes = [...kinds].map(([kind, at]) => shapeOver(at, kind, Mode.all)!);
    if (w.laid < w.planned.layers.length) {
      blocks.stamp(shapes);
      return;
    }
    const { planned } = w;
    civics.push(planned);
    works = undefined;
    props.civic(planned, groundAt);
    const lamp = planned.lamp;
    const front = cellOf(planned.plot, Math.floor(planned.plot.width / 2), -2);
    const way = worn([walk(front, hearthCell(), SQUARE - 0.5).line]);
    const [mx, mz] = middleOf(planned.plot);
    const square = planned.kind === 'well' ? pave(Math.hypot(mx - town!.hearth[0], mz - town!.hearth[2]) + 2.2) : [];
    blocks.stamp([...shapes, ...square, ...(planned.kind === 'well' || planned.kind === 'shrine' ? [] : way)], lamp && (() => needs.put(...lamp, Kind.lamp)));
    if (planned.kind === 'granary') granary = store(32, 0);
    refence();
    retask();
  }

  /** The next house: the best free plot a walk from the hearth; else the best up where no walk goes; else an upper floor. */
  function nextSite(): Site | undefined {
    const t = town!;
    const [hx, hz] = [t.hearth[0], t.hearth[2]];
    const found: { plot: Plot; score: number }[] = [];
    for (let tries = 0; tries < 600; tries++) {
      const angle = random() * Math.PI * 2;
      const out = FIRST[0] + Math.sqrt(random()) * (FOOTPRINT - 6 - FIRST[0]);
      const plot = plotAt(hx + Math.cos(angle) * out, hz + Math.sin(angle) * out, hx, hz);
      if (!fits(plot, t.taken, hx, hz)) continue;
      const [mx, mz] = middleOf(plot);
      const water = shoreFrom(mx, mz, 4)?.away ?? SHORE[1];
      found.push({ plot, score: -Math.hypot(mx - hx, mz - hz) * 0.1 - water * 0.04 });
    }
    found.sort((a, b) => b.score - a.score);
    let stalled: { plot: Plot; foot: Point } | undefined;
    for (const { plot: placed } of found.slice(0, 6)) {
      const plot = toRoute(placed);
      if (plot !== placed && !fits(plot, t.taken, hx, hz)) continue;
      const front = cellOf(plot, plot.door, -2);
      const way = walk(hearthSide(front), front, 0.5);
      if (way.reached) return siteOf(houseOf({ ...plot, courses: 0 }, groundAt, t.roof), false);
      stalled ??= { plot, foot: cellAt(...way.line.at(-1)!) };
    }
    if (stalled) return siteOf(houseOf({ ...stalled.plot, courses: 0 }, groundAt, t.roof), false, stalled.foot);
    if (allowed) return undefined;
    // The land is full: the nearest house of one storey takes another
    const fromHearth = (house: House) => Math.hypot(middleOf(house.plot)[0] - hx, middleOf(house.plot)[1] - hz);
    const low = t.houses.filter((house) => house.plot.storeys === 1 && dwelt(house.plot.use ?? 'cottage')).sort((a, b) => fromHearth(a) - fromHearth(b))[0];
    if (!low) return undefined;
    const plot: Plot = { ...low.plot, storeys: 2, courses: STOREY, kept: STOREY };
    grounds.set(plot, grounds.get(low.plot)!);
    const house = houseOf(plot, groundOf(plot), roofOf(plot), low.top + 1);
    props.drop(low);
    t.houses[t.houses.indexOf(low)] = house;
    return siteOf(house, true);
  }

  /**
   * A timber house rebuilt in stone and tile once the town has stone to spare: its walls replaced
   * course by course round its door, its old windows shuttered until the stone reaches them.
   */
  function rebuildSite(): Site | undefined {
    const t = town!;
    if (!quarry || stores!.stone.count < SPARE_STONE || t.houses.length < REBUILD_AT || hours - rebuiltAt < REBUILD_EVERY) return undefined;
    const old = t.houses.find((house) => house.plot.walls === 'timber') ?? t.houses.find((house) => house.plot.walls === 'cabin');
    if (!old) return undefined;
    rebuiltAt = hours;
    const roof = roofOf(old.plot) === Kind.thatch || roofOf(old.plot) === Kind.shingle ? Kind.tile : roofOf(old.plot);
    const plot: Plot = { ...old.plot, walls: 'stone', roof, footing: Kind.cobble, courses: 0, kept: 0 };
    groundOf(old.plot);
    grounds.set(plot, grounds.get(old.plot)!);
    rebuilt.push(plot);
    const house = houseOf(plot, groundOf(plot), roof);
    props.drop(old);
    doors.delete(old);
    t.houses[t.houses.indexOf(old)] = house;
    const whole = billOf(plot, roof, true);
    return { ...siteOf(house, true, undefined, { logs: Math.ceil(whole.logs * 0.4), stone: whole.stone, reed: 0 }), shuttered: old.windows };
  }

  /** A site for a house, with what it takes: an upper floor takes stone even where none lies in reach. */
  function siteOf(house: House, upgrade: boolean, foot?: Point, given?: Bill): Site {
    const bill = given ?? billOf(house.plot, roofOf(house.plot), quarry !== undefined || upgrade);
    if (upgrade && !given) {
      // Only the new storey's walls and the roof again
      const whole = billOf({ ...house.plot, storeys: 1 }, roofOf(house.plot), true);
      bill.logs = Math.ceil(whole.logs * 0.7);
      bill.stone = Math.max(4, Math.ceil(whole.stone * 0.5));
    }
    return { house, upgrade, foot, laid: -1, bill, delivered: { logs: 0, stone: 0, reed: 0 }, coming: { logs: 0, stone: 0, reed: 0 }, piles: {} };
  }

  /** What a site still lacks to lay its next quarter course, or undefined when it has all of it. */
  function lacking(s: Site) {
    const next = neededBy(s.house.plot, s.bill, Math.floor((s.house.plot.courses ?? 0) * 4 + 1) / 4);
    return MATERIALS.find((m) => s.delivered[m] < next[m]);
  }

  /** What a site's carriers stock it with: its bill up to three courses above its walls. */
  const aheadOf = (s: Site) => neededBy(s.house.plot, s.bill, (s.house.plot.courses ?? 0) + 3);

  /** Shows what waits at a site: what reached it less what its laid courses took. */
  function showSite(s: Site) {
    const used = neededBy(s.house.plot, s.bill, s.laid / 4);
    for (const m of MATERIALS) s.piles[m]?.show(s.delivered[m] - used[m]);
  }

  /** Starts building a site a walk reaches: claims its plot, stands its scaffold and wears the carriers' path. */
  function begin(s: Site) {
    const t = town!;
    s.foot = undefined;
    const { plot } = s.house;
    if (!s.upgrade) {
      s.house = houseOf(plot, groundOf(plot), roofOf(plot));
      t.houses.push(s.house);
      for (const key of s.house.columns) t.taken.add(key);
      clearRound(middleOf(plot), Math.hypot(plot.width, plot.depth) / 2, CLEAR.plot);
    }
    refence();
    props.scaffold(s.house);
    // Its stock laid by in front: logs to the left of the door, stones and reed to the right
    const ground = s.house.door[1];
    const lay = (m: Material, u: number, v: number) => {
      if (s.bill[m] <= 0) return;
      const [x, z] = cellOf(plot, u, v);
      const [, z1] = cellOf(plot, u + 1, v);
      s.piles[m] = props.pile(m, [x, ground, z], z1 === z, Math.min(12, s.bill[m]));
    };
    lay('logs', plot.door - 2, -3);
    lay('stone', plot.door + 2, -3);
    lay('reed', plot.door + 2, -4);
    const ways = MATERIALS.filter((m) => s.bill[m] > 0).map((m) => walk(frontOfStore(m), frontOf(s.house), 0.5).line);
    // A house rebuilt stands while its walls are replaced; one taking a storey is laid again to its eaves
    blocks.stamp([...(s.shuttered ? s.house.shapes.slice(1) : s.house.shapes), ...worn(ways)]);
    if (s.upgrade) props.shut(s.house, s.shuttered ?? s.house.windows);
    s.laid = Math.floor((plot.courses ?? 0) * 4);
    showSite(s);
  }

  /** Lays the courses a site has reached since last time, whole once finished, then moves its people into it. */
  function raise(s: Site) {
    const t = town!;
    const { plot } = s.house;
    const done = (plot.courses ?? 0) >= coursesOf(plot);
    const step = Math.floor((plot.courses ?? 0) * 4);
    if (step === s.laid && !done) return;
    s.laid = step;
    showSite(s);
    if (done) [plot.courses, plot.kept] = [undefined, undefined];
    const house = houseOf(done ? plot : { ...plot, courses: step / 4 }, groundOf(plot), roofOf(plot));
    // The clearing went in when the site began; the courses only add cells
    blocks.stamp(house.shapes.slice(1));
    // The old windows a rebuild's new courses have reached lose their shutters with them
    const left = s.shuttered?.filter((window) => window.at[1] - 0.5 - house.floor >= step / 4);
    if (left && left.length !== s.shuttered!.length) props.shut(s.house, (s.shuttered = left));
    if (!done) return;
    t.houses[t.houses.indexOf(s.house)] = house;
    props.unscaffold();
    props.drop(s.house);
    for (const pile of Object.values(s.piles)) pile.remove();
    props.house(house);
    blocks.stamp(worn([walk(doorCell(house), hearthCell(), SQUARE - 0.5).line]));
    if (!s.upgrade) for (let n = 0; n < PER_HOUSE && walkers.figures.length < MOST; n++) arrive(house.door);
    site = undefined;
    refence();
    retask();
  }

  /** Has everyone take a task again, a few a frame. */
  const retask = () => walkers.figures.forEach((_, n) => pending.add(n));

  /** The cell just off a store towards the hearth, where its loads are taken and left. */
  const frontOfStore = (stock: Material | 'food'): Point => {
    const t = town!;
    const { at } = t.spots[stock];
    return [at[0] + Math.sign(t.hearth[0] - 0.5 - at[0]) * 2, at[2] + Math.sign(t.hearth[2] - 0.5 - at[2]) * 2];
  };

  /** The kinds of rock a mason cuts. */
  const stony = (kind: number | undefined) => kind === Kind.stone || kind === Kind.basalt || kind === Kind.clay || kind === Kind.ash;

  /** The trees round the town clear of its plots, one to each trunk, nearest the woodpile first. */
  const felled = new Set<number>();
  function findTrees() {
    const t = town!;
    const [hx, hz] = hearthCell();
    const found: Tree[] = [];
    for (let dz = -TREES_WITHIN; dz <= TREES_WITHIN; dz++) {
      for (let dx = -TREES_WITHIN; dx <= TREES_WITHIN; dx++) {
        const [x, z] = [hx + dx, hz + dz];
        if (dx * dx + dz * dz > TREES_WITHIN * TREES_WITHIN || !terrain.treeAt(x, z) || t.taken.has(columnKey(x, z)) || felled.has(columnKey(x, z))) continue;
        found.push({ x, z, standing: true, left: LOGS_A_TREE });
      }
    }
    const [px, pz] = [t.pile[0], t.pile[2]];
    found.sort((a, b) => Math.hypot(a.x - px, a.z - pz) - Math.hypot(b.x - px, b.z - pz));
    // A thick trunk stands in more than one column: keep the first
    const near = new Set<number>();
    return found.filter((tree) => {
      if (near.has(columnKey(tree.x, tree.z))) return false;
      for (let dz = -2; dz <= 2; dz++) for (let dx = -2; dx <= 2; dx++) near.add(columnKey(tree.x + dx, tree.z + dz));
      return true;
    });
  }

  /**
   * Clears the trees within `reach` of a claimed circle round `middle`, `radius` across: each felled
   * whole, its logs stacked just outside the circle for the woodpile, a stump left where one stood
   * at the clearing's edge; so a town in the woods stands in a clearing that gave its first timber.
   */
  const stumps: { x: number; z: number; kind: number; at: number }[] = [];
  /** The clearings round the town's ground, each with the columns already swept for trunks and those a trunk was cut in. */
  const clearing: { middle: Point; out: number; swept: Set<number>; cut: Set<number> }[] = [];
  /** Swept clearings waiting for their felled trees to go, to clear the leaves left hanging. */
  const pruning: { area: (typeof clearing)[number]; at: number }[] = [];
  /** The trees cleared for the town's ground and the stumps left at its edges, so far. */
  const cleared = { felled: 0, stumps: 0 };
  function clearRound(middle: Point, radius: number, reach: number) {
    const out = radius + reach;
    for (let dz = -Math.ceil(out); dz <= out; dz++) {
      for (let dx = -Math.ceil(out); dx <= out; dx++) {
        const [x, z] = [Math.floor(middle[0] + dx), Math.floor(middle[1] + dz)];
        const away = Math.hypot(x + 0.5 - middle[0], z + 0.5 - middle[1]);
        // A thick trunk marks the columns beside its own: one tree to those already felled
        if (away > out || !terrain.treeAt(x, z) || felled.has(columnKey(x, z))) continue;
        let near = false;
        for (let oz = -1; oz <= 1 && !near; oz++) for (let ox = -1; ox <= 1 && !near; ox++) near = felled.has(columnKey(x + ox, z + oz));
        if (near) continue;
        let tree = trees.find((tree) => tree.standing && Math.abs(tree.x - x) <= 1 && Math.abs(tree.z - z) <= 1);
        if (!tree) trees.push((tree = { x, z, standing: true, left: LOGS_A_TREE }));
        tree.standing = false;
        // Gone from the land as it fills; the volume's trunk comes down as the area is swept
        needs.terrain.fell(x, z);
        felled.add(columnKey(x, z));
        const [ux, uz] = [(x + 0.5 - middle[0]) / (away || 1), (z + 0.5 - middle[1]) / (away || 1)];
        const [lx, lz] = away < radius + 1.5 ? [Math.floor(middle[0] + ux * (radius + 1.5)), Math.floor(middle[1] + uz * (radius + 1.5))] : [x, z];
        tree.logs = props.pile('logs', [lx, groundAt(lx, lz), lz], Math.abs(uz) > Math.abs(ux), LOGS_A_TREE);
        tree.logs.show(tree.left);
        tree.logsAt = [lx, lz];
      }
    }
    clearing.push({ middle, out, swept: new Set(), cut: new Set() });
  }

  /** Fells every trunk in the held columns of a clearing not yet swept, as a woodcutter's axe does, a stump left at its edge. */
  function sweep(area: (typeof clearing)[number]) {
    const t = town!;
    const { middle, out, swept, cut } = area;
    let left = 0;
    for (let dz = -Math.ceil(out); dz <= out; dz++) {
      for (let dx = -Math.ceil(out); dx <= out; dx++) {
        const [x, z] = [Math.floor(middle[0] + dx), Math.floor(middle[1] + dz)];
        const key = columnKey(x, z);
        const away = Math.hypot(x + 0.5 - middle[0], z + 0.5 - middle[1]);
        if (away > out || swept.has(key)) continue;
        if (!blocks.holds(x, z)) {
          left++;
          continue;
        }
        swept.add(key);
        // A house's or a plot's wood is no tree's
        if (t.taken.has(key)) continue;
        const land = terrain.landAt(x, z) ?? groundAt(x, z);
        for (let y = land - 1; y < land + 3; y++) {
          const kind = blocks.get(x, y, z);
          if (!barky(kind) && kind !== Kind.wood) continue;
          needs.fell(x, y, z);
          // A thick trunk stands on several columns: one tree to those beside one just cut
          let beside = false;
          for (let oz = -1; oz <= 1 && !beside; oz++) for (let ox = -1; ox <= 1 && !beside; ox++) beside = cut.has(columnKey(x + ox, z + oz));
          if (!beside) cleared.felled++;
          cut.add(key);
          if (away > out - 1.6) stumps.push({ x, z, kind, at: time + 2 });
          break;
        }
      }
    }
    return left === 0;
  }

  /** Clears the leaves a clearing's felling left hanging with no trunk to hold them. */
  function prune(area: (typeof clearing)[number]) {
    const t = town!;
    const { middle, out } = area;
    const seen = new Set<string>();
    const leafy = (kind: number) => woody(kind) && !barky(kind) && kind !== Kind.wood;
    for (let dz = -Math.ceil(out); dz <= out; dz++) {
      for (let dx = -Math.ceil(out); dx <= out; dx++) {
        const [x, z] = [Math.floor(middle[0] + dx), Math.floor(middle[1] + dz)];
        if (Math.hypot(x + 0.5 - middle[0], z + 0.5 - middle[1]) > out || !blocks.holds(x, z) || t.taken.has(columnKey(x, z))) continue;
        const land = terrain.landAt(x, z) ?? groundAt(x, z);
        for (let y = land; y < land + CANOPY; y++) {
          if (seen.has(`${x},${y},${z}`) || !leafy(blocks.get(x, y, z))) continue;
          // The cluster of foliage it belongs to, and whether any wood holds it
          const cluster: V3[] = [[x, y, z]];
          seen.add(`${x},${y},${z}`);
          let held = false;
          for (let k = 0; k < cluster.length && k < CLUSTER && !held; k++) {
            const [cx, cy, cz] = cluster[k]!;
            for (const [ox, oy, oz] of [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]] as const) {
              const [nx, ny, nz] = [cx + ox, cy + oy, cz + oz];
              const id = `${nx},${ny},${nz}`;
              if (seen.has(id) || !blocks.holds(nx, nz)) continue;
              const kind = blocks.get(nx, ny, nz);
              if (barky(kind) || kind === Kind.wood) held = true;
              else if (leafy(kind)) {
                seen.add(id);
                cluster.push([nx, ny, nz]);
              }
            }
          }
          if (!held && cluster.length < CLUSTER) for (const cell of cluster) needs.put(...cell, Kind.air);
        }
      }
    }
  }

  /** Fells a tree, leaving its stump; or, where the volume does not hold it yet, once it does. */
  function fellTree(tree: Tree) {
    tree.standing = false;
    // Its trunk cut into logs, laid by the stump on the side away from the town
    const [hx, hz] = hearthCell();
    const [ox, oz] = Math.abs(tree.x - hx) > Math.abs(tree.z - hz) ? [Math.sign(tree.x - hx), 0] : [0, Math.sign(tree.z - hz)];
    const [lx, lz] = [tree.x + ox * 2, tree.z + oz * 2];
    tree.logs = props.pile('logs', [lx, groundAt(lx, lz), lz], oz !== 0, LOGS_A_TREE);
    tree.logsAt = [lx, lz];
    tree.logs.show(tree.left);
    felled.add(columnKey(tree.x, tree.z));
    if (blocks.holds(tree.x, tree.z)) chop(tree);
    else unfelled.push(tree);
  }

  /** Takes a felled tree's cells away and leaves its stump. */
  function chop(tree: Tree) {
    const base = blocks.ground(tree.x, tree.z);
    for (let dy = 0; dy < 4; dy++) {
      for (let dz = -1; dz <= 1; dz++) {
        for (let dx = -1; dx <= 1; dx++) {
          const [x, y, z] = [tree.x + dx, base + dy, tree.z + dz];
          const kind = blocks.get(x, y, z);
          if (!woody(kind)) continue;
          const foot = blocks.ground(x, z);
          const stump = blocks.get(x, foot, z);
          needs.fell(x, y, z);
          needs.put(x, foot, z, woody(stump) ? stump : kind);
          return;
        }
      }
    }
  }

  /** The next tree a woodcutter may work, its way to the woodpile, and who works it; or none. */
  function treeFor(n: number) {
    for (const tree of trees) {
      if ((!tree.standing && tree.left <= 0) || (tree.by !== undefined && tree.by !== n)) continue;
      const way = walk(frontOfStore('logs'), [tree.x, tree.z], 1.6);
      if (!way.reached) {
        // No way to it: leave it be
        tree.standing = false;
        tree.left = 0;
        continue;
      }
      for (const other of trees) if (other.by === n) other.by = undefined;
      tree.by = n;
      return { tree, line: [...way.line].reverse() };
    }
    return undefined;
  }

  /** The kind at a column's top, as the volume holds it or the maps last showed it. */
  const topAt = (x: number, z: number) => (blocks.holds(x, z) ? blocks.get(x, blocks.ground(x, z) - 1, z) : terrain.surfaceAt(x, z)?.kind);

  /**
   * The nearest outcrop of stone within reach, where the land falls away beside it, as a bench to
   * cut: a face cut back slice by slice from its low side, down to the ground there, then deeper.
   * Stone counts as in reach where it shows: bare rock or scree at the top, or a face that falls
   * deeper than the soil over the rock, so a town on turf has none until rock is laid bare.
   */
  function findQuarry(): Quarry | undefined {
    const t = town!;
    const [hx, hz] = hearthCell();
    let best: { x: number; z: number; d: Point; score: number } | undefined;
    for (let dz = -STONE_WITHIN; dz <= STONE_WITHIN; dz += 2) {
      for (let dx = -STONE_WITHIN; dx <= STONE_WITHIN; dx += 2) {
        const out = Math.hypot(dx, dz);
        if (out < SQUARE + 10 || out > STONE_WITHIN) continue;
        const [x, z] = [hx + dx, hz + dz];
        if (t.taken.has(columnKey(x, z)) || trodden.has(columnKey(x, z)) || built(topAt(x, z) ?? 0)) continue;
        // Well clear of the houses, so no roof or wall counts as a face
        let clear = true;
        for (let dz = -5; dz <= 5 && clear; dz++) for (let dx = -5; dx <= 5 && clear; dx++) if (t.taken.has(columnKey(x + dx, z + dz))) clear = false;
        if (!clear) continue;
        const h = groundAt(x, z);
        if (h <= SEA + 2) continue;
        let drop = 0;
        let d: Point = [1, 0];
        for (const step of [[1, 0], [-1, 0], [0, 1], [0, -1]] as Point[]) {
          const fall = h - groundAt(x + step[0] * 3, z + step[1] * 3);
          if (fall > drop) [drop, d] = [fall, step];
        }
        if (!stony(topAt(x, z)) && drop <= SOIL) continue;
        const score = Math.min(drop, 6) * 2 - out * 0.08;
        if (!best || score > best.score) best = { x, z, d, score };
      }
    }
    if (!best) return undefined;
    const { x, z, d } = best;
    const across: Point = [-d[1], d[0]];
    const at = (along: number, side: number): Point => [x + d[0] * along + across[0] * side, z + d[1] * along + across[1] * side];
    const stand = at(2, 0);
    const floor = groundAt(...stand);
    const cells: V3[] = [];
    const ordered: { cell: V3; key: number }[] = [];
    for (let along = -1; along < BENCH[0] - 1; along++) {
      for (let side = -1; side < BENCH[1] - 1; side++) {
        const [cx, cz] = at(along, side);
        if (t.taken.has(columnKey(cx, cz))) continue;
        const top = groundAt(cx, cz) - 1;
        for (let y = top; y >= floor - DEEP; y--) {
          // The face first, slice by slice from the low side, each from the top; then the floor, a layer at a time
          const layer = y >= floor ? 0 : floor - y;
          ordered.push({ cell: [cx, y, cz], key: layer * 1e6 + (1 - along) * 1e4 - y * 10 + side + 1 });
        }
      }
    }
    ordered.sort((a, b) => a.key - b.key);
    for (const { cell } of ordered) cells.push(cell);
    // The stones left beside the bench and stacked a cell past, running away from it
    const rimAt = at(2, -2);
    const heap = [at(2, -5), at(2, -4), at(2, -3)];
    const room = ROOM.rim;
    const [px, pz] = heap[0]!;
    const rim = store(room, 0, props.pile('stone', [Math.min(px, heap[2]![0]), groundAt(px, pz), Math.min(pz, heap[2]![1])], across[0] !== 0, room));
    return { cells, middle: at(0, 0.5), stand, rim, rimAt, heap };
  }

  /** Where reed is cut, at the end of the way to the water; and a spot a little along the shore to fish from. */
  function findShore() {
    const t = town!;
    if (!t.shore || !t.shoreWay.length) {
      // No shore: thatch is cut from long grass at the town's edge
      const [hx, hz] = hearthCell();
      for (let k = 0; k < 64 && !reedAt; k++) {
        const angle = random() * Math.PI * 2;
        const at: Point = [Math.round(hx + Math.cos(angle) * FIELDS_OUT[1]), Math.round(hz + Math.sin(angle) * FIELDS_OUT[1])];
        if (topAt(...at) === Kind.grass && !t.taken.has(columnKey(...at)) && walk(hearthSide(at), at, 0.5).reached) reedAt = at;
      }
      return;
    }
    const end = t.shoreWay.at(-1)!;
    reedAt = cellAt(end[0], end[1]);
    let best: { at: Point; score: number } | undefined;
    for (let dz = -9; dz <= 9; dz++) {
      for (let dx = -9; dx <= 9; dx++) {
        const [x, z] = [reedAt[0] + dx, reedAt[1] + dz];
        const away = Math.hypot(dx, dz);
        if (away < 4 || wet(x, z) || ![[1, 0], [-1, 0], [0, 1], [0, -1]].some(([sx, sz]) => wet(x + sx!, z + sz!))) continue;
        const score = -Math.abs(away - 6);
        if (!best || score > best.score) {
          if (walk(reedAt, [x, z], 0.5).reached) best = { at: [x, z], score };
        }
      }
    }
    fishAt = best?.at;
  }

  /** The water beside a cell on the shore, for someone there to face; or, inland, the grass ahead, away from the hearth. */
  const waterBy = (at: Point): [number, number] => {
    for (const [dx, dz] of [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [-1, 1], [1, -1], [-1, -1]] as const) if (wet(at[0] + dx, at[1] + dz)) return [at[0] + 0.5 + dx * 2, at[1] + 0.5 + dz * 2];
    const [hx, hz] = hearthCell();
    return [at[0] * 2 - hx + 0.5, at[1] * 2 - hz + 0.5];
  };

  /** Lays out a field at the town's edge on flat, dry, open ground, if one fits, its earth turned. */
  function sowField() {
    const t = town!;
    const [hx, hz] = hearthCell();
    for (let tries = 0; tries < 400; tries++) {
      const angle = random() * Math.PI * 2;
      const out = FIELDS_OUT[0] + random() * (FIELDS_OUT[1] - FIELDS_OUT[0]);
      const [cx, cz] = [Math.round(hx + Math.cos(angle) * out), Math.round(hz + Math.sin(angle) * out)];
      const [w, l] = random() < 0.5 ? [FIELD[0], FIELD[1]] : [FIELD[1], FIELD[0]];
      const cells: V3[] = [];
      let [low, high] = [Infinity, -Infinity];
      let ok = true;
      // Clear of houses and the quarry by GAP, as plots keep off fields; of paths and trees by one
      for (let dz = -GAP; dz < l + GAP && ok; dz++) {
        for (let dx = -GAP; dx < w + GAP && ok; dx++) {
          const [x, z] = [cx + dx, cz + dz];
          const key = columnKey(x, z);
          if (t.taken.has(key)) ok = false;
          if (dx < -1 || dz < -1 || dx > w || dz > l) continue;
          if (trodden.has(key) || fence.has(key) || terrain.treeAt(x, z) || Math.hypot(x - hx, z - hz) > FOOTPRINT + 4) ok = false;
          if (dx < 0 || dz < 0 || dx >= w || dz >= l) continue;
          const h = groundAt(x, z);
          if (h <= SEA + 1) ok = false;
          [low, high] = [Math.min(low, h), Math.max(high, h)];
          cells.push([x, h, z]);
        }
      }
      if (!ok || high - low > 1) continue;
      const middle: Point = [cx + w / 2, cz + l / 2];
      // Its farmer works from the edge facing the hearth
      const toward = Math.abs(hx - middle[0]) > Math.abs(hz - middle[1]) ? [Math.sign(hx - middle[0]), 0] : [0, Math.sign(hz - middle[1])];
      const edge: Point = [Math.floor(middle[0] + toward[0]! * (w / 2 + 0.6)), Math.floor(middle[1] + toward[1]! * (l / 2 + 0.6))];
      if (!walk(hearthSide(edge), edge, 0.5).reached) continue;
      for (const [x, , z] of cells) t.taken.add(columnKey(x, z));
      const crop = props.crop(cells, w > l);
      crop.stage(Field.tilled);
      fields.push({ cells, middle, edge, crop, stage: Field.tilled, since: hours, baskets: 0 });
      return shapeOver(cells.map(([x, y, z]) => [x, y - 1, z]), Kind.soil, Mode.coat);
    }
    return undefined;
  }

  /** Moves the fields on: sown ones leaf and ripen with the hours. */
  function grow() {
    for (const field of fields) {
      const age = hours - field.since;
      const stage = field.stage === Field.sown && age >= GROWS[0] ? Field.leaf : field.stage === Field.leaf && age >= GROWS[0] + GROWS[1] ? Field.ripe : field.stage;
      if (stage === field.stage) continue;
      field.stage = stage;
      field.crop.stage(stage);
      if (stage === Field.ripe) {
        field.baskets = HARVEST;
        // Its farmer takes up the sickle
        for (const [n, role] of roster().entries()) if (role === 'farm') pending.add(n);
      }
    }
  }

  /** How many build: three, and a fourth once the town has sixteen people. */
  const crew = () => Math.min(4, Math.max(3, Math.floor(walkers.figures.length / 4)));

  /** The town's workshop, once it stands. */
  const workshop = () => civics.find((planned) => planned.kind === 'boatshed' || planned.kind === 'sawpit' || planned.kind === 'smithy');

  /** The roles of everyone by day, in order: builders and carriers while a house goes up, then the trades the land allows. */
  function roster(): Role[] {
    const count = walkers.figures.length;
    const roles: Role[] = [];
    if (site || works) {
      const builders = crew();
      const carriers = site ? Math.min(6, Math.max(2, Math.floor(count / 3))) : 0;
      for (let n = 0; n < builders; n++) roles.push('build');
      for (let n = 0; n < carriers; n++) roles.push('carry');
    }
    const shop = workshop();
    const open: Record<Role, boolean> = {
      build: false,
      carry: false,
      wood: trees.some((tree) => tree.standing || tree.left > 0),
      mason: quarry !== undefined,
      haul: quarry !== undefined,
      reed: reedAt !== undefined && town!.roof === Kind.thatch,
      fish: fishAt !== undefined,
      farm: fields.length > 0,
      water: town!.shore !== undefined || civics.some((planned) => planned.kind === 'well'),
      craft: shop !== undefined,
      errand: true,
      hearth: true,
    };
    const trades: Role[] = ['wood', 'wood', 'reed', 'reed', 'farm', 'mason', 'haul', 'craft', 'fish', 'water', 'craft', 'farm', 'mason', 'hearth', 'mason', 'farm', 'errand', 'fish', 'hearth', 'errand', 'errand'];
    // A farmer to each field, as many woodcutters, reed cutters and masons as their stores call for, and as many at the workshop as it has places
    const most: Partial<Record<Role, number>> = { farm: fields.length, wood: hands.wood, reed: hands.reed, mason: hands.mason, craft: shop?.stands.length ?? 0 };
    const taken: Partial<Record<Role, number>> = {};
    for (let k = 0; roles.length < count && k < trades.length * 4; k++) {
      const role = trades[k % trades.length]!;
      if (!open[role]) continue;
      if (most[role] !== undefined && (taken[role] = (taken[role] ?? 0) + 1) > most[role]!) continue;
      roles.push(role);
    }
    while (roles.length < count) roles.push('hearth');
    return roles;
  }

  /** The middle of a plot's local cell. */
  const pointIn = (plot: Plot, u: number, v: number): Point => {
    const [x, z] = cellOf(plot, u, v);
    return [x + 0.5, z + 0.5];
  };

  /** The task person `n` takes now; from indoors, out through the door first. */
  function taskOf(n: number): walkersOf.Task {
    const figure = walkers.figures[n]!;
    const [x, z] = cellAt(figure.x, figure.z);
    const indoors = town!.houses.find((house) => {
      const [u, v] = localOf(house.plot, x, z);
      return (house !== site?.house || site.shuttered) && u >= 0 && v >= 0 && u < house.plot.width && v < house.plot.depth;
    });
    if (!indoors) return taskFrom(n, [x, z]);
    const { plot } = indoors;
    const task = taskFrom(n, doorCell(indoors));
    if (task.kind === 'stand' && task.inside && homeOf(n) === indoors) return { ...task, line: [pointIn(plot, plot.door, 1)] };
    const exit: Point[] = [pointIn(plot, plot.door, 1), pointIn(plot, plot.door, 0)];
    return task.kind === 'stand' ? { ...task, line: [...exit, ...task.line] } : { ...task, lead: [...exit, ...(task.lead?.length ? task.lead : [task.line[0]!])] };
  }

  /** The task person `n` takes from a cell: their trade by day; the hearth or home by night. */
  function taskFrom(n: number, from: Point, as?: Role): walkersOf.Task {
    idle.delete(n);
    const t = town!;
    const figure = walkers.figures[n]!;
    const [hx, hz] = [t.hearth[0], t.hearth[2]];
    const ring = (k: number, count: number, radius = 2.6): walkersOf.Task => {
      const angle = (k / count) * Math.PI * 2 + n * 0.37;
      const spot: Point = [hx + Math.cos(angle) * radius, hz + Math.sin(angle) * radius];
      return { kind: 'stand', line: [...walk(from, cellAt(...spot), 0.5).line, spot], face: [hx, hz], working: k % 3 === 0, carry: 'none' };
    };
    const count = walkers.figures.length;
    const phase = phases[n] ?? 'work';
    const home = homeOf(n);
    if ((phase === 'asleep' || phase === 'up' || phase === 'home') && home) {
      // In through their own door to the cell past it
      const { plot } = home;
      const inner = pointIn(plot, plot.door, 1);
      return { kind: 'stand', line: [...walk(from, doorCell(home)).line, pointIn(plot, plot.door, 0), inner], face: pointIn(plot, plot.door, 2), working: false, carry: 'none', inside: true };
    }
    if (phase === 'shrine') {
      const shrine = civics.find((planned) => planned.kind === 'shrine')!;
      const stand = shrine.stands[n % shrine.stands.length]!;
      return { kind: 'stand', line: [...walk(from, cellAt(...stand.at), 0.5).line, stand.at], face: stand.face, working: false, carry: 'none' };
    }
    if (phase === 'gather') {
      // Round the fire on the side the smoke leaves alone, near ones first; every third pair turned to each other, talking
      const k = walkers.figures.slice(0, n).filter((_, m) => phases[m] === 'gather').length;
      const radius = k < 8 ? 2.6 : 3.6;
      const step = (GATHER_ARC * 2) / 7;
      const angle = Math.atan2(-DRIFT[1], -DRIFT[0]) - GATHER_ARC + (k % 8) * step + (k >= 8 ? step / 2 : 0);
      const spot: Point = [hx + Math.cos(angle) * radius, hz + Math.sin(angle) * radius];
      const talking = k % 6 < 2;
      const other = angle + (k % 2 ? -1 : 1) * step;
      const face: Point = talking ? [hx + Math.cos(other) * radius, hz + Math.sin(other) * radius] : [hx, hz];
      return { kind: 'stand', line: [...walk(from, cellAt(...spot), 0.5).line, spot], face, working: talking || k % 3 === 0, carry: 'none' };
    }
    if (phase === 'meal') return { ...(ring(n, count, 3.6) as walkersOf.Stand), working: false, carry: 'basket' };
    if (phase === 'errand') {
      const door = t.houses[(n * 5) % t.houses.length]!;
      return { kind: 'shuttle', line: walk(doorCell(door), hearthCell(), SQUARE - 0.5).line, lead: walk(from, doorCell(door)).line, out: 'none', home: 'none' };
    }
    if (phase === 'stall' && stallsAt[stallOf(n)]) {
      // Behind their stall, facing out over it
      const { at, face } = stallsAt[stallOf(n)]!;
      const behind: Point = [at[0] * 2 - face[0], at[2] * 2 - face[1]];
      return { kind: 'stand', line: [...walk(from, cellAt(...behind), 0.5).line, behind], face, working: false, carry: 'none' };
    }
    if (phase === 'market' && stallsAt.length) {
      // In front of a stall, at one of three places a cell apart
      const { at, face } = stallsAt[n % stallsAt.length]!;
      const [ox, oz] = [face[0] - at[0], face[1] - at[2]];
      const slot = (Math.floor(n / stallsAt.length) % 3) - 1;
      const spot: Point = [face[0] + ox * 0.3 + oz * slot * 0.9, face[1] + oz * 0.3 - ox * slot * 0.9];
      return { kind: 'stand', line: [...walk(from, cellAt(...spot), 0.5).line, spot], face: [at[0], at[2]], working: slot === 0, carry: n % 2 ? 'basket' : 'none' };
    }
    const roles = roster();
    let role = as ?? roles[n] ?? 'hearth';
    const lead = (line: walkersOf.Line) => walk(from, cellAt(...line[0]!)).line;
    const s = site;
    const st = stores!;
    if (role === 'build' && works && !s) {
      // Round a common building going up, at its front corners, its middle and a side, facing in
      const { plot } = works.planned;
      const k = n - roles.indexOf('build');
      const [u, v] = ([[-1, 0.5], [plot.width, 0.5], [plot.width / 2 - 0.5, -1.2], [-1, plot.depth - 1.5]] as const)[k % 4]!;
      const spot = pointIn(plot, u, v);
      return { kind: 'stand', line: [...walk(from, cellAt(...spot), 0.5).line, spot], face: middleOf(plot), working: true, carry: 'none' };
    }
    if (role === 'craft') {
      const shop = workshop()!;
      const stand = shop.stands[roles.slice(0, n).filter((r) => r === 'craft').length % shop.stands.length]!;
      return { kind: 'stand', line: [...walk(from, cellAt(...stand.at), 0.5).line, stand.at], y: shop.kind === 'sawpit' ? stand.y : undefined, face: stand.face, working: true, carry: 'none' };
    }
    if (role === 'build' && s) {
      const k = roles.indexOf('build');
      const builder = n - k;
      if (s.foot) {
        // Waiting at the foot of the way up, spread along it, facing the plot
        const [mx, mz] = middleOf(s.house.plot);
        const crew = roles.filter((r) => r === 'build' || r === 'carry').length;
        const along = (n - k - crew / 2) * 0.9;
        const [ax, az] = [s.foot[0] + 0.5 - mx, s.foot[1] + 0.5 - mz];
        const length = Math.hypot(ax, az) || 1;
        const spot: Point = [s.foot[0] + 0.5 - (az / length) * along, s.foot[1] + 0.5 + (ax / length) * along];
        return { kind: 'stand', line: [...walk(from, cellAt(...spot), 0.5).line, spot], face: [mx, mz], working: false, carry: 'none' };
      }
      const { plot, floor } = s.house;
      const u = [1, plot.width - 2, Math.floor(plot.width / 2), 2][builder]!;
      const [x, z] = cellOf(plot, u, -1);
      const [bx, bz] = cellOf(plot, u, 0);
      const high = (plot.courses ?? 0) >= 1.5;
      // Short of what the next course takes, they stand idle by the plot
      return { kind: 'stand', line: [...walk(from, [x, z], 0.5).line, [x + 0.5, z + 0.5]], y: high && !lacking(s) ? floor + STOREY : undefined, face: [bx + 0.5, bz + 0.5], working: lacking(s) === undefined, carry: lacking(s) === undefined && looks('people') ? 'hammer' : 'none' };
    }
    if (role === 'carry' && s) {
      const crew = roles.slice(0, n).filter((r) => r === 'carry').length;
      if (s.foot) {
        const [mx, mz] = middleOf(s.house.plot);
        const spot: Point = [s.foot[0] + 0.5 + (crew - 1) * 0.9, s.foot[1] + 0.5];
        return { kind: 'stand', line: [...walk(from, cellAt(...spot), 0.5).line, spot], face: [mx, mz], working: false, carry: 'beam' };
      }
      // What the site lacks most for its next two courses, from a store that has it if any does
      const ahead = aheadOf(s);
      const short = MATERIALS.filter((m) => s.delivered[m] + s.coming[m] < ahead[m]);
      const stocked = short.filter((m) => st[m].count > 0 || (m === 'stone' && quarry && quarry.rim.count > 0));
      const m = stocked.length ? stocked[crew % stocked.length] : short[crew % Math.max(1, short.length)];
      // With the woodpile empty, a carrier brings logs to the site straight from a felled tree's stack
      const stack = m === 'logs' && st.logs.count === 0 ? trees.find((tree) => !tree.standing && tree.left > 0 && tree.logsAt) : undefined;
      if (stack) {
        const line = [...walk(frontOf(s.house), stack.logsAt!, 1.2).line].reverse();
        return {
          kind: 'shuttle',
          line,
          lead: lead(line),
          out: 'log',
          home: 'none',
          face: [stack.logsAt![0] + 0.5, stack.logsAt![1] + 0.5],
          pick: () => {
            if (site !== s || stack.left <= 0 || st.logs.count > 0 || s.delivered.logs + s.coming.logs >= aheadOf(s).logs) {
              pending.add(n);
              return false;
            }
            stack.left--;
            stack.logs?.show(stack.left);
            s.coming.logs++;
            return true;
          },
          drop: () => {
            s.coming.logs--;
            if (site !== s) return give(st.logs);
            s.delivered.logs++;
            showSite(s);
          },
          lost: () => {
            s.coming.logs--;
            stack.logs?.show(++stack.left);
          },
        };
      }
      // With the stone pile empty, a carrier brings stones to the site straight from the quarry's rim
      const rim = m === 'stone' && st.stone.count === 0 && quarry && quarry.rim.count > 0 ? quarry : undefined;
      if (rim) {
        const line = [...walk(frontOf(s.house), rim.rimAt, 1.5).line].reverse();
        let load = 0;
        return {
          kind: 'shuttle',
          line,
          lead: lead(line),
          out: 'stone',
          home: 'none',
          pick: () => {
            const wanted = aheadOf(s).stone - s.delivered.stone - s.coming.stone;
            if (site !== s || quarry !== rim || st.stone.count > 0 || wanted <= 0) {
              pending.add(n);
              return false;
            }
            load = 0;
            while (load < Math.min(CARRIED, wanted) && take(rim.rim)) load++;
            s.coming.stone += load;
            return load > 0;
          },
          drop: () => {
            s.coming.stone -= load;
            for (let k = 0; k < load; k++) {
              if (site !== s) give(st.stone);
              else s.delivered.stone++;
            }
            if (site === s) showSite(s);
          },
          lost: () => {
            s.coming.stone -= load;
            for (let k = 0; k < load; k++) give(rim.rim);
          },
        };
      }
      // None of it anywhere to carry: they go and get it, a load at a time, then look again
      const producer = m && !as && st[m].count === 0 ? PRODUCERS[m] : undefined;
      if (producer) {
        const task = taskFrom(n, from, producer);
        if (task.kind !== 'shuttle') return task;
        const { drop } = task;
        return {
          ...task,
          drop: () => {
            drop?.();
            pending.add(n);
          },
        };
      }
      if (m) {
        // A load to a trip where the store has it: beams on the shoulder, stones in a hod, sheaves in an armful
        const line = walk(frontOfStore(m), frontOf(s.house), 0.5).line;
        let load = 0;
        return {
          kind: 'shuttle',
          line,
          lead: lead(line),
          out: m === 'logs' ? 'beam' : m === 'stone' ? 'stone' : 'sheaf',
          home: 'none',
          pick: () => {
            const wanted = aheadOf(s)[m] - s.delivered[m] - s.coming[m];
            if (site !== s || wanted <= 0) {
              pending.add(n);
              return false;
            }
            load = 0;
            while (load < Math.min(CARRIED, wanted) && take(st[m])) load++;
            s.coming[m] += load;
            // Out of this, and another the site lacks is stocked: carry that instead
            if (load === 0) {
              const ahead = aheadOf(s);
              if (MATERIALS.some((other) => other !== m && st[other].count > 0 && s.delivered[other] + s.coming[other] < ahead[other])) pending.add(n);
            }
            return load > 0;
          },
          drop: () => {
            s.coming[m] -= load;
            for (let k = 0; k < load; k++) {
              if (site !== s) give(st[m]);
              else s.delivered[m]++;
            }
            if (site === s) showSite(s);
          },
          lost: () => {
            s.coming[m] -= load;
            for (let k = 0; k < load; k++) give(st[m]);
          },
        };
      }
    }
    if (role === 'wood' && roomIn(st.logs)) {
      const found = treeFor(n);
      if (found) {
        const { tree, line } = found;
        let load = 0;
        return {
          kind: 'shuttle',
          line,
          lead: lead(line),
          out: 'log',
          home: 'axe',
          tool: 'axe',
          face: [tree.x + 0.5, tree.z + 0.5],
          work: () => (tree.standing ? WORK.fell : WORK.log),
          pick: () => {
            if (tree.standing) {
              fellTree(tree);
              return 'again';
            }
            if (tree.left <= 0 || !roomIn(st.logs)) {
              if (tree.left <= 0) tree.logs?.remove();
              if (tree.left <= 0) tree.logs = undefined;
              tree.by = undefined;
              pending.add(n);
              return false;
            }
            load = Math.min(LOGS_A_TRIP, tree.left);
            tree.left -= load;
            tree.logs?.show(tree.left);
            return true;
          },
          drop: () => {
            for (let k = 0; k < load; k++) give(st.logs);
          },
          lost: () => tree.logs?.show((tree.left += load)),
        };
      }
    }
    // A mason whose rim is full carries the stones in
    if (role === 'mason' && quarry && !roomIn(quarry.rim)) role = 'haul';
    if (role === 'mason' && quarry) {
      const q = quarry;
      const line = [...walk(q.rimAt, q.stand, 0.5).line].reverse();
      return {
        kind: 'shuttle',
        line,
        lead: lead(line),
        out: 'stone',
        home: 'pick',
        tool: 'pick',
        face: [q.middle[0] + 0.5, q.middle[1] + 0.5],
        work: WORK.stone,
        pick: () => {
          // A full rim: carry the stones in instead
          if (!roomIn(q.rim) || quarry !== q) {
            pending.add(n);
            return false;
          }
          // The next cell of rock in the bench, skipping any gone already
          for (let cell = q.cells.shift(); cell; cell = q.cells.shift()) {
            if (blocks.holds(cell[0], cell[2]) && blocks.get(...cell) === Kind.air) continue;
            needs.put(...cell, Kind.air);
            return true;
          }
          // Cut out: the next outcrop
          quarry = findQuarry();
          refence();
          pending.add(n);
          return false;
        },
        drop: () => give(q.rim),
      };
    }
    if (role === 'haul' && quarry && roomIn(st.stone)) {
      const q = quarry;
      const line = [...walk(frontOfStore('stone'), q.rimAt, 1.5).line].reverse();
      let load = 0;
      return {
        kind: 'shuttle',
        line,
        lead: lead(line),
        out: 'stone',
        home: 'none',
        pick: () => {
          if (!roomIn(st.stone) || quarry !== q) {
            pending.add(n);
            return false;
          }
          load = 0;
          while (load < CARRIED && take(q.rim)) load++;
          return load > 0;
        },
        drop: () => {
          for (let k = 0; k < load; k++) give(st.stone);
        },
        lost: () => {
          for (let k = 0; k < load; k++) give(q.rim);
        },
      };
    }
    /** A trade at the shore, bringing `units` home a trip: reed comes in armfuls of two sheaves. */
    const shoreTask = (at: Point, stock: Store, front: Point, tool: walkersOf.Carry, out: walkersOf.Carry, work: number, units = 1): walkersOf.Task => {
      const line = [...walk(front, at, 0.5).line].reverse();
      return {
        kind: 'shuttle',
        line,
        lead: lead(line),
        out,
        home: tool,
        tool,
        face: waterBy(at),
        work,
        pick: () => {
          if (roomIn(stock)) return true;
          pending.add(n);
          return false;
        },
        drop: () => {
          for (let k = 0; k < units; k++) give(stock);
        },
      };
    };
    if (role === 'reed' && reedAt && roomIn(st.reed)) return shoreTask(reedAt, st.reed, frontOfStore('reed'), 'sickle', 'sheaf', WORK.reed * 2, 2);
    if (role === 'fish' && fishAt && roomIn(st.food)) return shoreTask(fishAt, st.food, frontOfStore('food'), 'rod', 'fish', WORK.fish);
    if (role === 'farm') {
      const field = fields[roles.slice(0, n).filter((r) => r === 'farm').length];
      if (field) {
        const ripe = field.stage === Field.ripe;
        // The harvest goes to the granary once it stands, else to the crates by the square
        const barn = civics.find((planned) => planned.kind === 'granary');
        const kept = barn && granary ? granary : st.food;
        const line = [...walk(barn ? cellAt(...barn.stands[0]!.at) : frontOfStore('food'), field.edge, 0.5).line].reverse();
        return {
          kind: 'shuttle',
          line,
          lead: lead(line),
          out: 'basket',
          home: ripe ? 'sickle' : 'hoe',
          tool: ripe ? 'sickle' : 'hoe',
          face: field.middle,
          work: ripe ? WORK.harvest : WORK.field,
          pick: () => {
            if (field.stage === Field.ripe) {
              if (field.baskets <= 0 || !ripe) return false;
              field.baskets--;
              if (field.baskets === 0) {
                field.stage = Field.stubble;
                field.crop.stage(Field.stubble);
                pending.add(n);
              }
              return true;
            }
            if (ripe) {
              pending.add(n);
              return false;
            }
            // Tilling the stubble in, then sowing; tending what grows
            if (field.stage === Field.stubble) field.stage = Field.tilled;
            else if (field.stage === Field.tilled) [field.stage, field.since] = [Field.sown, hours];
            field.crop.stage(field.stage);
            return 'again';
          },
          drop: () => give(kept),
          lost: () => field.baskets++,
        };
      }
    }
    const well = civics.find((planned) => planned.kind === 'well');
    if (role === 'water' && well) {
      // From the well to a door with a full bucket, drawing it first
      const door = t.houses[(n * 3 + days) % t.houses.length]!;
      const at = well.stands[0]!.at;
      const line = [at, ...walk(cellAt(...at), doorCell(door)).line];
      return { kind: 'shuttle', line, lead: lead(line), out: 'bucket', home: 'none', work: 7, face: middleOf(well.plot) };
    }
    if (role === 'water' && t.shore) {
      const shore = walk(hearthSide([t.shore.x, t.shore.z]), [t.shore.x, t.shore.z], 1.5).line;
      return { kind: 'shuttle', line: shore, lead: walk(from, cellAt(...shore[0]!)).line, out: 'none', home: 'bucket' };
    }
    // Nothing for their trade to do now: they look again in a while
    if (role !== 'hearth' && role !== 'errand') idle.add(n);
    if (role !== 'hearth' && n % 2 === 0) {
      const door = t.houses[(n * 7) % t.houses.length]!;
      return { kind: 'shuttle', line: walk(doorCell(door), hearthCell(), SQUARE - 0.5).line, lead: walk(from, doorCell(door)).line, out: figure.seed < 0.5 ? 'basket' : 'none', home: 'none' };
    }
    return ring(n, count);
  }

  /** Takes a quarry's cut, its stand and rim, and two cells round them, out of the land plots and fields may use. */
  function claim(q: Quarry) {
    for (const [x, z] of [...q.cells.map(([x, , z]) => [x, z] as Point), q.stand, q.rimAt, ...q.heap]) for (let dz = -2; dz <= 2; dz++) for (let dx = -2; dx <= 2; dx++) town!.taken.add(columnKey(x + dx, z + dz));
  }

  /** A person's house: two to a house in the order they came; while theirs is built on, the next one lived in. */
  function homeOf(n: number) {
    const all = town!.houses;
    for (let k = 0; k < all.length; k++) {
      const house = all[(Math.floor(n / PER_HOUSE) + k) % all.length]!;
      if (house !== site?.house) return house;
    }
    return undefined;
  }

  /** The stall person `n` keeps on a market day, or -1: the last to come keep them, so the builders keep building. */
  const stallOf = (n: number) => n - (walkers.figures.length - stallsAt.length);

  /** What person `n` is about at an hour, from the day's turns, their draws and their house's bedtime. */
  function phaseOf(n: number, hour: number): Phase {
    const [a, b, c, e, f] = turns[n]!;
    const home = homeOf(n);
    const bed = within(TURNS.bed, home ? bedtimeOf(home) : 0.5);
    if (marketDay && stallOf(n) >= 0 && hour >= MARKET[0] - 0.6 && hour < MARKET[1] + 0.2 * stallOf(n)) return 'stall';
    if (hour < within(TURNS.wake, a!) || hour >= bed) return 'asleep';
    if (hour < within(TURNS.out, b!)) return 'up';
    if (hour < within(TURNS.back, c!)) {
      // One a day walks to the shrine at the monument and stops there a while
      if (civics.some((planned) => planned.kind === 'shrine') && n === (days * 5 + 3) % walkers.figures.length && hour >= SHRINE[0] && hour < SHRINE[1]) return 'shrine';
      const visit = within([MARKET[0], MARKET[1] - VISIT], e!);
      if (marketDay && hour >= visit && hour < visit + VISIT) return 'market';
      const meal = within(TURNS.meal, e!);
      if (n % 3 === 1 && hour >= meal && hour < meal + MEAL) return 'meal';
      return 'work';
    }
    if (n % 8 === 5 && hour >= 20 && hour < 22.5) return 'errand';
    if (f! < GATHER && hour < within(TURNS.gathered, f! / GATHER)) return 'gather';
    return 'home';
  }

  /** When a house goes to bed, through the span: the houses in the order of their draws, spread evenly. */
  function bedtimeOf(house: House) {
    const lived = town!.houses.filter((other) => other !== site?.house).sort((a, b) => drawOf(a) - drawOf(b));
    return lived.length > 1 ? lived.indexOf(house) / (lived.length - 1) : 0.5;
  }

  /** Whether anyone is home and awake in a house: its windows lit after dark, its chimney smoking. */
  function awake(house: House) {
    return walkers.figures.some((figure, n) => figure.inside && homeOf(n) === house && (phases[n] === 'up' || phases[n] === 'home'));
  }

  /** Adds a person at a point, with their draws for the day. */
  function arrive(at: readonly number[]) {
    walkers.add(at);
    turns.push(Array.from({ length: 5 }, () => random()));
    phases.push('work');
  }

  /** Places for the market's stalls round the square's edge, on its worn ground but clear of the stores, the fire and the houses. */
  function placeStalls() {
    const t = town!;
    const [hx, hz] = [t.hearth[0], t.hearth[2]];
    const away = t.shore ? Math.atan2(hz - t.shore.z, hx - t.shore.x) : 0;
    const placed: { at: V3; face: Point }[] = [];
    for (const [turn, out] of [0.62, -0.62, 1.9, -1.9, 2.75, -2.75, 0.25, -0.25, 1.55, -1.55].flatMap((turn) => [[turn, 1.6], [turn, 2.6]] as const)) {
      if (placed.length >= STALLS) break;
      const [ux, uz] = [Math.cos(away + turn), Math.sin(away + turn)];
      const at: V3 = [hx + ux * (SQUARE + out), 0, hz + uz * (SQUARE + out)];
      const clear = [-1, 0, 1].every((s) => [0, 1].every((r) => {
        const [x, z] = cellAt(at[0] - uz * s + ux * r, at[2] + ux * s + uz * r);
        const key = columnKey(x, z);
        return !t.taken.has(key) && !fence.has(key) && Math.abs(groundAt(x, z) - t.hearth[1]) <= 1 && !placed.some((p) => Math.hypot(p.at[0] - x, p.at[2] - z) < 3.5);
      }));
      if (!clear) continue;
      at[1] = groundAt(Math.floor(at[0]), Math.floor(at[2]));
      placed.push({ at, face: [hx + ux * (SQUARE + 0.2), hz + uz * (SQUARE + 0.2)] });
    }
    return placed;
  }

  /** Lays the town out once the first monument stands and the land round it is known. */
  function found() {
    const monument = needs.monument();
    const forced = needs.at?.();
    if ((needs.at ? !forced : !monument) || !blocks.ready) return false;
    const where = forced ?? hearthNear(monument!.x, monument!.z);
    if (!where) return false;
    town = plan(where.x, where.z);
    const t = town;
    trees = findTrees();
    // The square cleared of trees first, then the way to water, so the first houses keep off it as later ones keep off every path
    clearRound([t.hearth[0], t.hearth[2]], SQUARE + 3, CLEAR.plot);
    refence();
    if (t.shore) t.shoreWay = walk(hearthSide([t.shore.x, t.shore.z]), [t.shore.x, t.shore.z], 1.5).line;
    const shoreWorn = worn([t.shoreWay]);
    // The quarry before the houses, which keep off it and build of wood without it
    quarry = findQuarry();
    if (quarry) claim(quarry);
    firstHouses();
    for (const house of t.houses) clearRound(middleOf(house.plot), Math.hypot(house.plot.width, house.plot.depth) / 2, CLEAR.plot);
    refence();
    const sown: Shape[] = [];
    for (let n = 0; n < FIELDS; n++) {
      const field = sowField();
      if (field) sown.push(field);
      refence();
    }
    // The trees left standing round the town, the cleared ones' stacks first
    trees = [...trees.filter((tree) => !tree.standing), ...findTrees()];
    findShore();
    stores = {
      logs: store(ROOM.logs, START.logs, props.pile('logs', t.spots.logs.at, t.spots.logs.alongX, ROOM.logs)),
      stone: store(ROOM.stone, quarry ? START.stone : 0, props.pile('stone', t.spots.stone.at, t.spots.stone.alongX, ROOM.stone)),
      reed: store(ROOM.reed, t.roof === Kind.thatch ? START.reed : 0, props.pile('reed', t.spots.reed.at, t.spots.reed.alongX, ROOM.reed)),
      food: store(ROOM.food, START.food, props.pile('food', t.spots.food.at, t.spots.food.alongX, ROOM.food)),
    };
    const roads = t.houses.map((house) => walk(doorCell(house), hearthCell(), SQUARE - 0.5).line);
    // The ways to the work: the quarry's rim, the fields' edges and the reed bed
    const work = [
      ...(quarry ? [walk(frontOfStore('stone'), quarry.rimAt, 1.5).line] : []),
      ...fields.map((field) => walk(frontOfStore('food'), field.edge, 0.5).line),
      ...(reedAt && t.roof === Kind.thatch ? [walk(frontOfStore('reed'), reedAt, 0.5).line] : []),
    ];
    const [hx, hy, hz] = t.hearth.map(Math.floor) as V3;
    blocks.stamp([...t.houses.flatMap((house) => house.shapes), ...shoreWorn, ...worn(roads), ...worn(work), ...sown, ...square()], () => needs.put(hx, hy - 1, hz, Kind.lamp));
    props.fire(t.hearth);
    for (const house of t.houses) props.house(house);
    for (let n = 0; n < PEOPLE; n++) {
      const angle = (n / PEOPLE) * Math.PI * 2;
      arrive([t.hearth[0] + Math.cos(angle) * 3, t.hearth[1], t.hearth[2] + Math.sin(angle) * 3]);
    }
    stallsAt = placeStalls();
    stallsAt.forEach(({ at, face }, k) => props.stall(k, at, face));
    refence();
    return true;
  }

  return {
    /** The people, and what the town holds finer or farther than a cell. */
    drawings: [people.renderer, props.renderer],
    /** What it draws in colour only, casting no shadow: the houses' stand-ins and window panes. */
    unshadowed: [props.outer],
    /** The people as they stand now, for shots. */
    figures: walkers.figures,
    /** Whether people stand near enough to the eye to cast shadows. */
    near: (eye: readonly number[]) => town !== undefined && Math.hypot(town.hearth[0] - eye[0]!, town.hearth[2] - eye[2]!) < FOOTPRINT + 80,

    /** Lays the town once it can, then grows it, runs its people and puffs its smoke. */
    update(dt: number, eye: readonly number[]) {
      time += dt;
      if (!town && !found()) return;
      const t = town!;
      const hour = needs.hour();
      // The hours as they pass; a jump of the clock, as a shot or the player sets it, grows nothing
      const passed = hourWas === undefined ? 0 : (hour - hourWas + 24) % 24;
      if (passed < 1) hours += passed;
      // A day passes as the clock runs over midnight, not as a shot sets it back
      if (hourWas !== undefined && hour < hourWas && passed < 1) {
        days++;
        marketDay = days % MARKET_EVERY === 2;
      }
      hourWas = hour;
      const dark = hour < WORKDAY[0] || hour >= WORKDAY[1];
      // A woodpile, reed rack or stone pile that stays empty half a day calls another hand to it, until it fills
      for (const [stock, role] of [['logs', 'wood'], ['reed', 'reed'], ['stone', 'mason']] as const) {
        const count = stores![stock].count;
        emptyFor[stock] = count <= EMPTY[0] ? emptyFor[stock] + (passed < 1 ? passed : 0) : count >= EMPTY[1] ? 0 : emptyFor[stock];
        if (hands[role] < HANDS && emptyFor[stock] >= EMPTY_FOR) {
          hands[role]++;
          emptyFor[stock] = 0;
          retask();
        } else if (hands[role] > 1 && count >= ROOM[stock]) {
          hands[role] = 1;
          retask();
        }
      }
      // Supper: each house's people eat from the store as night falls
      if (dark && night === false) for (let n = 0; n < Math.ceil(walkers.figures.length / 6); n++) if (!take(stores!.food) && granary) take(granary);
      night = dark;
      // Each person to what the hour has them about, as their turn comes
      walkers.figures.forEach((_, n) => {
        const phase = phaseOf(n, hour);
        if (phase === phases[n]) return;
        phases[n] = phase;
        pending.add(n);
      });
      // The stalls go up as their keepers reach them and come down as they leave
      stallsAt.forEach((_, k) => {
        const n = walkers.figures.length - stallsAt.length + k;
        props.showStall(k, phases[n] === 'stall' && walkers.standing(n));
      });
      if ((thinkIn -= dt) <= 0) {
        thinkIn = THINK;
        grow();
        if (!quarry && (seekIn -= THINK) <= 0) {
          seekIn = SEEK_STONE;
          quarry = findQuarry();
          if (quarry) {
            claim(quarry);
            refence();
            blocks.stamp(worn([walk(frontOfStore('stone'), quarry.rimAt, 1.5).line]));
            retask();
          }
        }
        // Each clearing's trunks come down as the volume holds them; their stumps after, once the land fills without them
        for (const area of clearing.filter(sweep)) {
          clearing.splice(clearing.indexOf(area), 1);
          pruning.push({ area, at: time + PRUNE_AFTER });
        }
        for (const due of pruning.filter((due) => due.at <= time)) {
          pruning.splice(pruning.indexOf(due), 1);
          prune(due.area);
        }
        // A stump waits until the volume holds its column
        for (const stump of stumps.filter((stump) => stump.at <= time && blocks.holds(stump.x, stump.z))) {
          stumps.splice(stumps.indexOf(stump), 1);
          needs.put(stump.x, groundAt(stump.x + 1, stump.z), stump.z, stump.kind);
          cleared.stumps++;
        }
        for (const tree of unfelled.filter((tree) => blocks.holds(tree.x, tree.z))) {
          unfelled.splice(unfelled.indexOf(tree), 1);
          chop(tree);
        }
        if (!site && !works && growing) {
          // A common building when the town has grown to it, then a house rebuilt when stone is spare, else a new one
          const next = nextWorks();
          if (next && next !== 'short') {
            works = next;
            layWorks(works);
            refence();
            retask();
          } else if (next !== 'short') {
            site = rebuildSite() ?? nextSite();
            if (site && !site.foot) begin(site);
            if (site) retask();
          }
        } else if (site?.foot) {
          // Waiting at the foot: does a walk reach the plot yet?
          const { plot } = site.house;
          const front = cellOf(plot, plot.door, -2);
          if (walk(hearthSide(front), front, 0.5).reached) {
            begin(site);
            retask();
          }
        }
      }
      if (works && !dark) {
        const builders = crew();
        let working = 0;
        for (let n = 0; n < builders; n++) if (walkers.standing(n)) working++;
        works.done += (dt * working) / LAYER;
        if (works.done >= 1) {
          works.done -= 1;
          layWorks(works);
        }
      }
      if (site && !site.foot && !dark) {
        const builders = crew();
        // Short of what the next course takes, the builders down tools until it comes
        const short = lacking(site) !== undefined;
        if (short !== stalled) {
          stalled = short;
          for (let n = 0; n < builders; n++) pending.add(n);
        }
        let working = 0;
        if (!short) for (let n = 0; n < builders; n++) if (walkers.standing(n)) working++;
        const { plot } = site.house;
        const before = plot.courses ?? 0;
        plot.courses = Math.min(coursesOf(plot), before + (dt * working) / COURSE);
        // Builders climb to the scaffold's walk once the walls pass their heads
        if (before < 1.5 && plot.courses >= 1.5) for (let n = 0; n < builders; n++) pending.add(n);
        raise(site);
      }
      let tasked = 0;
      for (const n of pending) {
        if (tasked++ >= TASKS_A_FRAME) break;
        pending.delete(n);
        walkers.assign(n, taskOf(n), false);
      }
      if ((idleIn -= dt) <= 0) {
        idleIn = IDLE_RECHECK;
        for (const n of idle) pending.add(n);
      }
      if ((puffIn -= dt) <= 0) {
        puffIn = PUFF;
        effects.smoke([t.hearth[0], t.hearth[1] + 0.8, t.hearth[2]], DRIFT);
      }
      // A chimney smokes while its house is lived in and someone is home and awake, twice as hard at a meal
      const meal = MEALS.some(([from, to]) => hour >= from && hour < to);
      // Doors swing in as someone comes to them and shut behind
      for (const house of t.houses) {
        if (house === site?.house) continue;
        const [wx, wz] = pointIn(house.plot, house.plot.door, 0);
        const near = walkers.figures.some((figure) => !figure.inside && Math.abs(figure.x - wx) < DOOR_NEAR && Math.abs(figure.z - wz) < DOOR_NEAR && Math.hypot(figure.x - wx, figure.z - wz) < DOOR_NEAR);
        const was = doors.get(house) ?? 0;
        const angle = near ? Math.min(DOOR_OPEN, was + dt * DOOR_SWING) : Math.max(0, was - dt * DOOR_SWING);
        if (angle === was) continue;
        doors.set(house, angle);
        props.swing(house, angle);
      }
      // The smithy's chimney smokes while the smith works
      const shop = workshop();
      if (shop?.smoke && !dark && (forgeIn -= dt) <= 0) {
        forgeIn = PUFF * 1.5;
        effects.smoke(shop.smoke, DRIFT);
      }
      for (const house of t.houses) {
        if (!house.smoke || house === site?.house) continue;
        const home = awake(house);
        props.light(house, home || (hour >= TURNS.wake[1] && hour < 16));
        if (!home || !smokes(house, night === true)) continue;
        const next = (puffs.get(house) ?? 0) - dt;
        if (next <= 0) effects.smoke(house.smoke, DRIFT);
        puffs.set(house, next <= 0 ? PUFF * (meal ? 1 : 2) : next);
      }
      walkers.update(dt, needs.dusk(), standOn);
      people.update(walkers.figures, eye);
      props.update(time, needs.dusk(), eye, far);
    },

    standOn,

    /**
     * Builds up to `count` houses at once by the growth rule, finished, as a shot does to stand a
     * grown town without waiting days for it; stops where the next plot needs a way up.
     */
    build(count: number) {
      if (!town) return;
      for (let n = 0; n < count; n++) {
        const next = site ?? nextSite();
        if (!next || next.foot) break;
        site = next;
        if (next.laid < 0) begin(next);
        next.delivered = { ...next.bill };
        next.house.plot.courses = coursesOf(next.house.plot);
        raise(next);
      }
    },

    /** Limits the land the town may build on, as a shot does to stage a stall; `undefined` frees all its footprint. */
    only(where: ((x: number, z: number) => boolean) | undefined) {
      allowed = where;
    },
    /** Whether the town looks for new plots; a shot pauses it while it stages one. */
    set growing(on: boolean) {
      growing = on;
    },
    /** Whether the town shows its stand-ins and glows from afar; a timing shot turns them off to cost them. */
    set far(on: boolean) {
      far = on;
    },

    /** The town as it stands, for shots and tests. */
    get laid() {
      return (
        town && {
          hearth: town.hearth,
          shore: town.shore,
          shoreWay: town.shoreWay,
          pile: town.pile,
          spots: town.spots,
          houses: town.houses,
          roof: town.roof,
          stores: stores && Object.fromEntries(Object.entries(stores).map(([name, kept]) => [name, kept.count])),
          quarry: quarry && { middle: quarry.middle, stand: quarry.stand, left: quarry.cells.length, rim: quarry.rim.count },
          trees: { left: trees.filter((tree) => tree.standing).length, felled: felled.size, nearest: trees.find((tree) => tree.standing) },
          fields: fields.map((field) => ({ middle: field.middle, stage: field.stage })),
          reed: reedAt,
          fish: fishAt,
          days,
          market: marketDay,
          stalls: stallsAt,
          phases: phases.reduce<Record<string, number>>((counts, phase) => ((counts[phase] = (counts[phase] ?? 0) + 1), counts), {}),
          lit: town.houses.filter((house) => house !== site?.house && awake(house)).length,
          hands: { ...hands },
          emptyFor: { logs: Math.round(emptyFor.logs), reed: Math.round(emptyFor.reed), stone: Math.round(emptyFor.stone) },
          civics: civics.map((planned) => ({ kind: planned.kind, middle: middleOf(planned.plot), front: pointIn(planned.plot, planned.plot.width / 2 - 0.5, -6), floor: planned.floor, size: Math.max(planned.plot.width, planned.plot.depth), lamp: planned.lamp })),
          works: works && { kind: works.planned.kind, middle: middleOf(works.planned.plot), laid: works.laid, of: works.planned.layers.length },
          granary: granary?.count,
          opened: [...doors].filter(([house, angle]) => angle > 1 && town!.houses.includes(house)).map(([house]) => ({ door: house.door, middle: middleOf(house.plot), floor: house.floor })),
          cleared: { ...cleared },
          rebuilt: rebuilt.map((plot) => ({ middle: middleOf(plot), front: pointIn(plot, plot.door, -7), floor: town!.houses.find((house) => house.plot === plot)?.floor ?? 0 })),
          site: site && { house: site.house, foot: site.foot, upgrade: site.upgrade, rebuild: site.shuttered !== undefined, courses: site.house.plot.courses ?? 0, of: coursesOf(site.house.plot), bill: site.bill, delivered: site.delivered, lacking: lacking(site) },
        }
      );
    },

    destroy() {
      people.destroy();
      props.destroy();
    },
  };
}
