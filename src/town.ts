import type { TgpuRoot } from 'typegpu';
import { Mode, type Blocks, type Shape } from './blocks.ts';
import { barky, built, Kind, SEA, woody } from './cells.ts';
import * as civicOf from './civic.ts';
import { billOf, Field, give, GROWS, HARVEST, MATERIALS, neededBy, roomIn, store, take, type Bill, type Material, type Store } from './economy.ts';
import type { Effects } from './effects.ts';
import { smokes } from './households.ts';
import { looks } from './look.ts';
import * as buildings from './buildings.ts';
import { boxShape, cellOf, columnKey, coursesOf, dwelt, houseOf, localOf, mark, middleOf, riseOf, STOREY, STYLES, wades, type House, type Plot, type Style, type Use, type Walls } from './houses.ts';
import { SEED } from './land.ts';
import * as peopleOf from './people.ts';
import * as propsOf from './props.ts';
import type { Crop, Pile, Stock } from './props.ts';
import { terraceOf } from './terrace.ts';
import type { Terrain } from './terrain.ts';
import * as walkersOf from './walkers.ts';
import { wayBetween, type Point } from './ways.ts';

/**
 * A grey-box toy behind `?light&town`: a hamlet near the first monument, on a shore or a shelf, with
 * a hearth at its middle and a fixed footprint round it. It starts as a few houses, block edits
 * from the grammar in `houses.ts`, and grows: while there is a free plot on its land a walk from
 * the hearth, its builders raise a house there course by course through the day, and each new
 * house brings more people; when its land is full, houses take an upper floor. Where the only free
 * plot lies up a cliff, the builders first cut a flight of steps up to it from the nearest way.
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
const PEOPLE = 15;
const PER_HOUSE = 3;
const MOST = 48;
/** A course's work in builder-seconds, and the hours builders work. */
const COURSE = 32;
/** The units a carrier takes to a site, or a hauler from the quarry, a trip. */
const CARRIED = 3;
/** The stones a barrow brings in from the quarry's rim. */
const BARROW = 6;
const WORKDAY = [7, 18.5] as const;
/** How often the town looks for its next plot or a way up to it, and how many people it sets walking a frame. */
const THINK = 1;
const TASKS_A_FRAME = 4;
/** The trade that brings in each material, which a carrier with none to carry takes up a while. */
const PRODUCERS = { logs: 'wood', reed: 'reed', stone: 'mason' } as const;
/** Seconds between looks for work by those whose trade had none. */
const IDLE_RECHECK = 15;
/** The water carriers' party at the hearth: how long it waits for them all, in seconds, the gap each sets out after the last, and their one pace. */
const PARTY = { gather: 20, gap: 2.5, pace: 1.2, fill: 3, pour: 2 } as const;
/** How far from the hearth the town fells trees and cuts stone, and the logs a felled tree gives. */
const TREES_WITHIN = 112;
/** Once those are gone, how far out the woodcutters go to a stand of their own, and the trips home it takes to wear a track to it. */
const FAR_WITHIN = 170;
const TRACK_AFTER = 3;
const STONE_WITHIN = 110;
const LOGS_A_TREE = 10;
/** Split logs a woodcutter carries home a trip. */
const LOGS_A_TRIP = 2;
/** How far round a plot, a common building and a lane the trees are cleared, in cells: round a plot past where any crown would overhang its roof. */
const CLEAR = { plot: 8, civic: 4, lane: 2 } as const;
/** How high over the land a clearing's hanging leaves are looked for, the most cells a loose cluster has, and the seconds after a sweep they are. */
const CANOPY = 24;
const CLUSTER = 600;
const PRUNE_AFTER = 3;
/** How far a town with no stand within `FAR_WITHIN`, above the tree line, sends for the timber it cannot do without, and the logs that is a house: its lintels and door. */
const REMOTE = 260;
const LINTELS = 2;
/** The most cells a woodcutter climbs in a step on the way to a far stand. */
const SCRAMBLE = 2;
/** The cells a second someone walks out of the town's sight, for a fetch from beyond its ways. */
const WALK_PACE = 1.2;
/** The most seconds a fetch from beyond the town's ways keeps someone out of sight, so it ends within a working day. */
const FETCH_MOST = 90;
/** How far from the hearth a walk may go: across the town, and out to the work beyond it. */
const ACROSS = FOOTPRINT + 24;
const OUT = REMOTE + 8;
/** Game hours a store stays empty before another hand takes up an axe, sickle or pick, the most hands a store calls, and the stock that counts as empty and as filled again. */
const EMPTY_FOR = 12;
const HANDS = 3;
/** How deep standing water may be for people and barrows to wade it, and past how far from the hearth the water is fetched by a line of carriers. */
const WADE = 0.3;
const CARRY = { far: 55, hands: 5 };
/** The most hands a hard-pressed trade takes: woodcutters ranging out to the woodlot, masons cutting for a town of stone. */
const PRESSED = 5;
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
const ROOM = { logs: 24, stone: 18, reed: 16, food: 16, rim: 12 } as const;
/** The stones a cell of rock dresses into. */
const STONES_A_CELL = 2;
const START = { logs: 16, stone: 8, reed: 8, food: 8 } as const;
/** The fields: how many strips side by side in one block, each strip's size, and how far out the block lies. */
const FIELDS = 4;
const FIELD = [9, 28] as const;
/** The orchard at the fields' end: its side, and its trees' spacing. */
const ORCHARD = 16;
const ORCHARD_STEP = 5;
const FIELDS_OUT = [30, 46] as const;
/** A strip along a near shore's margin. */
const MARGIN_FIELD = [5, 16] as const;
/** The houses lived in when the town starts a second cluster at a destination out past its footprint, how many go there, and how far round its middle. */
const SECOND_AT = 12;
const SECOND_HOUSES = 5;
const SECOND_REACH = 14;
/**
 * A day's turns, in game hours, each spread over its span by a person's draw, and bed by their
 * house's: waking, out to work, the midday meal for a third of the workers, home from work, the
 * end of the gathering at the hearth, and bed.
 */
const TURNS = { wake: [5.3, 6.2], out: [6.5, 7.6], meal: [11.4, 13.2], back: [18.3, 19.4], gathered: [19.8, 21.6] } as const;
/** When the households go to bed, by their place in the order, hours past midnight over 24: most by 23:00, a few up past it, the last one or two past 02:00. */
const BEDTIMES = [
  [0, 21.2],
  [0.72, 23],
  [0.9, 25.7],
  [0.91, 26.2],
  [1, 27.2],
] as const;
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
/** Builder-seconds a cell of rise or fall takes on a flight of steps cut up to a plot. */
const CUT = 3;
/** Builder-seconds a common building's layer takes. */
const LAYER = 26;
/** How far above or below the hearth a common building's ground may lie. */
const CIVIC_LEVEL = 6;
/** How near a store's spot or a stall a common building may come. */
const STORE_CLEAR = 5.5;
const WELL_CLEAR = 3;
/** Game hours the builders wait for a common building's stock before building a house meanwhile. */
const WAIT_FOR_WORKS = 24;
/** The stone a town keeps in store to spare before it rebuilds a timber house in stone, the houses it has first, and game hours between rebuilds. */
const SPARE_STONE = 12;
const REBUILD_AT = 9;
/** The houses lived in when the town raises a mill where water or wind drives one, and a chapel once it has its shrine. */
const MILL_AT = 10;
const CHAPEL_AT = 14;
const REBUILD_EVERY = 30;
/** Hours a burnt house's footings lie before the town builds on them again, or anything else after the last house burnt; and the lodgers a house takes in past its own. */
const RUIN_LIES = 24;
const LODGERS = 1;
/** The first of the town, its builders and carriers, who stay by the hearth with no roof left, to build it again. */
const CAMP = 6;
/** A founding party's pace in cells a second, and the spacing it keeps in file. */
const PARTY_PACE = 1.25;
const FILE = 2.2;
/** The logs a party's new town stacks after its first house before it builds another. */
const WOODPILE = 16;
/** How far from a party's hearth its garden strip lies. */
const GARDEN = [7, 16] as const;

/** A line's length, the point `at` cells along it, and the part of it between two distances along. */
const lineLength = (line: walkersOf.Line) => {
  let length = 0;
  for (let k = 1; k < line.length; k++) length += Math.hypot(line[k]![0] - line[k - 1]![0], line[k]![1] - line[k - 1]![1]);
  return length;
};
function pointAlong(line: walkersOf.Line, at: number): Point {
  for (let k = 1; k < line.length; k++) {
    const [a, b] = [line[k - 1]!, line[k]!];
    const step = Math.hypot(b[0] - a[0], b[1] - a[1]);
    if (at <= step) return [a[0] + ((b[0] - a[0]) * at) / (step || 1), a[1] + ((b[1] - a[1]) * at) / (step || 1)];
    at -= step;
  }
  return [...line.at(-1)!] as Point;
}
function lineBetween(line: walkersOf.Line, from: number, to: number): walkersOf.Line {
  const points: Point[] = [pointAlong(line, from)];
  let along = 0;
  for (let k = 1; k < line.length; k++) {
    along += Math.hypot(line[k]![0] - line[k - 1]![0], line[k]![1] - line[k - 1]![1]);
    if (along > from && along < to) points.push([...line[k]!] as Point);
  }
  points.push(pointAlong(line, Math.max(from, to)));
  return points;
}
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
  terrain: Pick<Terrain, 'landAt' | 'heightAt' | 'treeAt' | 'surfaceAt' | 'fell'>;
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
  /** The settled surface of standing water over a column above the sea's, a tarn's or a pond's, or undefined. Default none. */
  water?: (x: number, z: number) => number | undefined;
  /** Where to cut the quarry, as a staged toy sets it; else the best face within reach of the hearth. */
  quarryNear?: { x: number; z: number };
  /** Columns people walk over however deep the water stands, as a ford's stones. */
  crossing?: (x: number, z: number) => boolean;
  /** How far from the hearth the town looks for water, as a staged toy's far lake asks; else 80. */
  shoreReach?: number;
  /** How near the shore must lie for the town to sink its well, as a staged dry town's; else it sinks one anywhere. */
  wellReach?: number;
  /** The walls the town's new houses take, as a staged town of its quarry's stone; else its land's. */
  walls?: Walls;
  /** The longest way barrows take stone from the quarry, as a staged toy's, past which it comes by hand; else any way. */
  haulReach?: number;
  /** The strips a dry town sows along water that comes within its well's reach, as a staged pond's margin. Default none. */
  margin?: number;
}

export interface Options {
  /** Kenney's characters, split into their parts. */
  characters: peopleOf.Characters;
  /** The use of the town's `n`th building, as a shot sets a hamlet's; dwellings of the land's kinds by default. */
  uses?: (n: number) => Use;
  /** Parts of the town left out, as a timing shot does to cost each. Default none. */
  leaveOut?: readonly Part[];
  /** The town's own draws, so two towns lay out apart; the world's seed by default. */
  seed?: number;
  /** How a party founds the town: its people, what its cart brings, and no houses but those it builds. Default fifteen people, the usual stores and four houses. */
  party?: { people: number; stores: Partial<Record<Material | 'food', number>> };
  /** The style the town builds in, read when it is laid, as a party's town reads its land before its hearthstone's flags; else the land's at its hearth. */
  style?: () => Style | undefined;
}

/** The parts a timing shot may leave out: the people, the fields' crops, the hedge, the orchard and the second cluster. */
export type Part = 'people' | 'fields' | 'hedges' | 'orchard' | 'second';

/** What a person is about: abed, up at home before work, at work, at the midday meal or the market, keeping a stall, at the hearth after work, home for the evening, out with a lantern, gone to the shrine, keeping the fire late, or gone from the town, burnt out with no room left for them. */
type Phase = 'asleep' | 'up' | 'work' | 'meal' | 'market' | 'stall' | 'gather' | 'home' | 'errand' | 'shrine' | 'watch' | 'away' | 'party' | 'trade';

/** A draw spread over a span. */
const within = ([a, b]: readonly [number, number], t: number) => a + (b - a) * t;
/** A house's own draw, from its plot's place, so it keeps it through an upgrade. */
const drawOf = (house: House) => ((((house.plot.x * 73856093) ^ (house.plot.z * 19349663)) >>> 0) % 997) / 997;

interface Site {
  house: House;
  upgrade: boolean;
  /** For a house rebuilt in stone, the windows its old walls keep until the new courses reach them, shuttered. */
  shuttered?: House['windows'];
  /** Where its builders start while no walk reaches it, cutting their way up. */
  foot?: Point;
  /** The flight they cut first: each column on the way, its ground and the ground it is cut or built to, and the builder-seconds done on the next. */
  flight?: { cells: { x: number; z: number; from: number; to: number }[]; done: number };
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
  /** On a slope, the pad its builders cut level first: its cuts and fills, how many cells they move, and the builder-seconds done. */
  pad?: Pad & { done: number };
}

/** A level pad cut into a slope for a common building, as the square is terraced: its middle, how far its level runs, the level stood on, its cuts and fills, and how many cells they move. */
interface Pad {
  x: number;
  z: number;
  platform: number;
  stand: number;
  shapes: Shape[];
  cells: number;
}

/** A field at the town's edge: its cells, its crop, where it is in its round and since when. */
interface Plantation {
  cells: V3[];
  middle: Point;
  /** Where its farmer stands, on its edge towards the hearth. */
  edge: Point;
  crop?: Crop;
  stage: number;
  since: number;
  baskets: number;
  /** A strip of a pond's margin, withered to stubble while the pond is beyond the well's reach. */
  margin?: boolean;
  withered?: boolean;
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
  const random = seeded(options.seed ?? Math.imul(Math.round(SEED.x), 0x9e3779b1) ^ Math.round(SEED.y));
  const pick = <T>(items: readonly T[]) => items[Math.floor(random() * items.length)]!;
  const people = peopleOf.create(root, MOST, options.characters);
  const walkers = walkersOf.create(random);
  const props = propsOf.create(root);
  const without = new Set(options.leaveOut);
  /** The ground the volume last showed at each column, which walks keep to when the eye is far off. */
  const seen = new Map<number, number>();
  /** The ground at a column: the volume's where it holds it, else as it last held it, else the finest map's. */
  const groundAt = (x: number, z: number) => {
    const key = columnKey(x, z);
    if (!blocks.holds(x, z)) return seen.get(key) ?? terrain.landAt(x, z) ?? terrain.heightAt(x, z) ?? 0;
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
  let seekWoodIn = SEEK_STONE;
  /** The stones cut and hauled in, and the logs brought in, so far. */
  const flow = { cut: 0, hauled: 0, logs: 0 };
  /** Whether the site's builders wait for what the next course takes. */
  let stalled = false;
  let puffIn = 0;
  /** People whose trade had nothing for them, and the seconds until they look again. */
  const idle = new Set<number>();
  let idleIn = 0;
  let forgeIn = 0;
  let night: boolean | undefined;
  let time = 0;
  /** The water carriers waiting at the hearth to set out together, and when the last set out. */
  const party = { waiting: new Set<number>(), since: 0, going: false, left: -Infinity };
  /** Whether water carrier `n` sets out now: once all are by the hearth, or the party has waited long enough, one at a time. */
  const setsOut = (n: number, roles: readonly Role[]) => {
    for (const k of party.waiting) if (roles[k] !== 'water') party.waiting.delete(k);
    // One set out long ago and the rest never came: the party breaks up and gathers afresh
    if (party.going && time - party.left > PARTY.gather) [party.going, party.waiting] = [false, new Set()];
    if (!party.waiting.size && !party.going) party.since = time;
    party.waiting.add(n);
    if (!party.going && (party.waiting.size >= roles.filter((r) => r === 'water').length || time - party.since > PARTY.gather)) party.going = true;
    if (!party.going || time - party.left < PARTY.gap) return false;
    party.waiting.delete(n);
    party.left = time;
    if (!party.waiting.size) party.going = false;
    return true;
  };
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
  /** The far stand the woodcutters work once the near trees are gone, the trips home from it, and the track worn to it. */
  /** The far stand the woodcutters range to; `beyond` when no walk reaches it, so they go as far as the way goes and come back laden after a while. */
  let woodlot: { x: number; z: number; trips: number; track?: Point[]; beyond?: boolean } | undefined;
  /** The second cluster's middle, the destination it grew by, and the lane worn from it to the hearth. */
  let second: { x: number; z: number; by: Point; lane?: Point[] } | undefined;
  /** The orchard's trees by the fields, and the columns its trees and the hedge stand in, which no one walks through. */
  let orchard: [number, number][] = [];
  const enclosed = new Set<number>();
  /** The fields' block: its first strip's corner and size, and the strips laid beside it, from `lo` to `hi`. */
  let block: { cx: number; cz: number; w: number; l: number; lo: number; hi: number } | undefined;
  /** The block of strips sown along a near shore, once water comes within the well's reach. */
  let margin: typeof block;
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
  const hands = { wood: 1, reed: 1, mason: 1, water: 1 };
  const emptyFor = { logs: 0, reed: 0, stone: 0 };
  /** The common building going up, those standing, and the store the granary holds the harvest in once it stands. */
  let works: Works | undefined;
  const civics: civicOf.Planned[] = [];
  let granary: Store | undefined;
  /** Each plot's roof where it differs from the town's, as a house rebuilt in stone and tile has; and when the last rebuild began. */
  const roofOf = (plot: Plot) => plot.roof ?? town!.roof;
  let rebuiltAt = -Infinity;
  /** The quarry's way to the stone pile as the last haul walked it, and whether barrows take it. */
  let haulWay: { line: walkersOf.Line; length: number; taken: boolean } | undefined;
  const rebuilt: Plot[] = [];
  /** Burnt houses' plots, their footings left, and the hour each burnt; and the people who left the town for want of room, the last to have come. */
  const ruins: { plot: Plot; at: number }[] = [];
  /** The hour the last house burnt: the town starts nothing new for `RUIN_LIES` after, so it builds nothing into a fire still burning. */
  let burntAt = -Infinity;
  const away = new Set<number>();
  /** The people setting out to found a town, each its way and what it carries, and those gone with it for good. */
  const leaving = new Map<number, { gather: Point; line: walkersOf.Line; carry: walkersOf.Carry; going: boolean }>();
  /** People carrying to another town and back: out along a way in file with a load, then home along it; `set` once they have the walk in hand. */
  const trips = new Map<number, { line: walkersOf.Line; carry: walkersOf.Carry; home: boolean; set: boolean }>();
  /** The columns of ways to other towns worn into the turf, and the ways still to wear where the volume does not hold them yet. */
  const wornWay = new Set<number>();
  const wearing: Point[][] = [];
  let wearIn = 0;
  /** What the stores keep back from the town's own building, set aside for another town. */
  const held: Record<Stock, number> = { logs: 0, stone: 0, reed: 0, food: 0 };
  /** Whether the town has looked for a plot in its footprint and found none. */
  let full = false;
  const parted = new Set<number>();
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
      for (let out = from; out <= (needs.shoreReach ?? SHORE[1]) && (!best || out < best.away); out += 2) {
        const [wx, wz] = [Math.round(x + ux * out), Math.round(z + uz * out)];
        const h = terrain.landAt(wx, wz);
        if (h === undefined) break;
        if (h <= SEA || (needs.water?.(wx, wz) ?? -Infinity) > h + WADE) {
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
    return buildings.plan(use, { x: cx, z: cz, toward: [hx, hz], land, materials: { stone: quarry !== undefined, logs: !woodless }, neighbours: town?.houses.map((house) => house.plot), style: town?.style }, random);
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
  /**
   * Whether a plot stands on the town's dry land, gentle enough to step, clear of the hearth and
   * other plots, within `reach` of its cluster's middle; trees on it are cleared when it is begun.
   */
  function fits(plot: Plot, taken: Set<number>, hx: number, hz: number, cx = hx, cz = hz, reach = FOOTPRINT) {
    let [low, high] = [Infinity, -Infinity];
    for (let v = -GAP; v < plot.depth + GAP; v++) {
      for (let u = -GAP; u < plot.width + GAP; u++) {
        const [x, z] = cellOf(plot, u, v);
        if (taken.has(columnKey(x, z))) return false;
        if (Math.hypot(x + 0.5 - hx, z + 0.5 - hz) < SQUARE + 3 || Math.hypot(x + 0.5 - cx, z + 0.5 - cz) > reach) return false;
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
    const style = options.style?.() ?? buildings.styleAt(land, hx, hz);
    const roof = STYLES[style].roof;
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
    return { hearth, houses, shore, pile: spots.logs.at, spots, roof, style, taken, shoreWay: [] as Point[] };
  }

  /** The first few houses round the hearth, off the paths worn so far. */
  function firstHouses() {
    const t = town!;
    const [hx, hz] = [t.hearth[0], t.hearth[2]];
    for (let tries = 0; tries < 3000 && t.houses.length < (options.party ? 0 : STARTING); tries++) {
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


  // Walking: round houses and a cell about them, the site's scaffold, the woodpile, the fire, trees and water
  const heightAt = (x: number, z: number) => groundAt(x, z);
  /** Whether water stands too deep to wade over a column: the sea's, or a tarn's or pond's settled surface. */
  const wet = (x: number, z: number) => groundAt(x, z) <= SEA || (needs.water?.(x, z) ?? -Infinity) > groundAt(x, z) + WADE;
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
    for (const key of enclosed) fence.add(key);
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
  const blocked = (x: number, z: number) => fence.has(columnKey(x, z)) || (wet(x, z) && needs.crossing?.(x, z) !== true) || (terrain.treeAt(x, z) === true && !felled.has(columnKey(x, z))) || needs.keepOut?.(x, z) === true;
  /** The walk from a cell to another, or towards it as far as one goes; `climb` cells up a step at most, as a woodcutter scrambles up to a far stand. */
  function walk(from: Point, to: Point, near = 0, climb = 1) {
    const t = town!;
    const arrived = (x: number, z: number) => Math.hypot(x - to[0], z - to[1]) <= near;
    const [hx, hz] = [Math.floor(t.hearth[0]), Math.floor(t.hearth[2])];
    // Walks within the town search its land alone; those out to the work search the wider land
    const across = Math.max(Math.abs(from[0] - hx), Math.abs(from[1] - hz), Math.abs(to[0] - hx), Math.abs(to[1] - hz)) < ACROSS - 2;
    return wayBetween(from, arrived, to, [hx, hz], across ? ACROSS : OUT, climb === 1 ? heightAt : (x, z) => heightAt(x, z) / climb, blocked);
  }
  const cellAt = (x: number, z: number): Point => [Math.floor(x), Math.floor(z)];
  /**
   * How stone comes along a way from the quarry: by barrow, `BARROW` stones a trip, within the
   * haul's reach, else by hand, `CARRIED`; the stone pile's own way is kept for shots.
   */
  const hauled = (line: walkersOf.Line, own = false) => {
    let length = 0;
    for (let k = 1; k < line.length; k++) length += Math.hypot(line[k]![0] - line[k - 1]![0], line[k]![1] - line[k - 1]![1]);
    const taken = needs.haulReach === undefined || length <= needs.haulReach;
    if (own) haulWay = { line, length, taken };
    return taken ? { carry: 'barrow' as const, most: BARROW } : { carry: 'stone' as const, most: CARRIED };
  };
  const hearthCell = () => cellAt(town!.hearth[0], town!.hearth[2]);
  /** Whether trees or a woodlot a woodcutter walks to will bring logs. */
  const woodComes = () => trees.length > 0 || (woodlot !== undefined && !woodlot.beyond);
  /** Whether the town has a source of its own for a stock: trees, its quarry, its reed bed or its fields. */
  const sourceOf = (kind: Stock) => (kind === 'logs' ? woodComes() : kind === 'stone' ? quarry !== undefined : kind === 'reed' ? reedAt !== undefined : fields.length > 0);
  /** What the town's own building still takes of a stock, or for food a basket for each of its people. */
  const keepOf = (kind: Stock) => (kind === 'food' ? walkers.figures.length - away.size : site ? Math.max(0, site.bill[kind as Material] - site.delivered[kind as Material]) : 0);

  /**
   * A flight of steps up or down to a cell no walk reaches: the walk there as if no slope were too
   * steep, its ground then cut back or built up so no step climbs more than a cell, from both ends.
   */
  function flightTo(from: Point, to: Point): Site['flight'] {
    const [hx, hz] = hearthCell();
    const way = wayBetween(from, (x, z) => Math.hypot(x - to[0], z - to[1]) <= 0.5, to, [hx, hz], ACROSS, (x, z) => heightAt(x, z) / 64, blocked);
    if (!way.reached) return undefined;
    const cells: Point[] = [];
    const seenAt = new Set<number>();
    for (let n = 1; n < way.line.length; n++) {
      const [a, b] = [way.line[n - 1]!, way.line[n]!];
      const steps = Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) * 2);
      for (let k = 0; k <= steps; k++) {
        const cell = cellAt(a[0] + ((b[0] - a[0]) * k) / steps, a[1] + ((b[1] - a[1]) * k) / steps);
        const key = columnKey(...cell);
        if (seenAt.has(key)) continue;
        cells.push(cell);
        seenAt.add(key);
      }
    }
    const ground = cells.map(([x, z]) => groundAt(x, z));
    const graded = [...ground];
    for (let n = 1; n < graded.length; n++) graded[n] = Math.min(Math.max(graded[n]!, graded[n - 1]! - 1), graded[n - 1]! + 1);
    for (let n = graded.length - 2; n >= 0; n--) graded[n] = Math.min(Math.max(graded[n]!, graded[n + 1]! - 1), graded[n + 1]! + 1);
    return { cells: cells.map(([x, z], n) => ({ x, z, from: ground[n]!, to: graded[n]! })).filter((cell) => cell.from !== cell.to), done: 0 };
  }

  /** Cuts or builds a flight's next column: the bank above its tread to air, or stone under it, the tread cobbled. */
  function stepOf(cell: NonNullable<Site['flight']>['cells'][number]) {
    const { x, z, from, to } = cell;
    const air: V3[] = [];
    const fill: V3[] = [];
    for (let y = to; y < from; y++) air.push([x, y, z]);
    for (let y = from - 1; y < to - 1; y++) fill.push([x, y, z]);
    const shapes = [shapeOver(air, Kind.air, Mode.all), shapeOver(fill, Kind.stone, Mode.all), shapeOver([[x, to - 1, z]], Kind.cobble, Mode.all)];
    blocks.stamp(shapes.filter((shape) => shape !== undefined));
  }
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
  function worn(lines: readonly (readonly Point[])[], wide = false): Shape[] {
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
          // An approach lane three cells wide all the way; other paths wide by the hearth, one or two cells out
          const half = wide ? 1.5 : near < 14 ? 1 : random() < 0.35 ? 0.9 : 0.5;
          for (let dz = -2; dz <= 2; dz++) for (let dx = -2; dx <= 2; dx++) if (Math.hypot(dx, dz) <= half) wear(Math.floor(x) + dx, Math.floor(z) + dz);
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

  /** Whether a common building fits a plot: dry, gentle ground clear of plots, the stores and stalls, its front a walk from the hearth. Trees on it are felled. */
  function civicFits(plot: Plot, rise: number, paths: boolean, clear = STORE_CLEAR, graded = false) {
    const t = town!;
    const no = (why: string) => {
      rejected[why] = (rejected[why] ?? 0) + 1;
      return false;
    };
    let [low, high] = [Infinity, -Infinity];
    for (let v = -2; v <= plot.depth; v++) {
      for (let u = -1; u <= plot.width; u++) {
        const [x, z] = cellOf(plot, u, v);
        const key = columnKey(x, z);
        if (t.taken.has(key)) return no('taken');
        if (u < 0 || v < 0 || u >= plot.width || v >= plot.depth) continue;
        if (fence.has(key)) return no('fence');
        if (!paths && trodden.has(key)) return no('path');
        if (allowed && !allowed(x, z)) return no('outside');
        // Clear of the stores' piles, which run along from their spots, and of the stalls
        if ([...Object.values(t.spots), ...stallsAt].some(({ at }) => Math.hypot(at[0] - x, at[2] - z) < clear)) return no('stores');
        const h = groundAt(x, z);
        if (h <= SEA + 1) return no('wet');
        [low, high] = [Math.min(low, h), Math.max(high, h)];
      }
    }
    if (graded) return true;
    if (high - low > rise) return no('steep');
    if (Math.abs(low - t.hearth[1]) > CIVIC_LEVEL) return no('level');
    const front = cellOf(plot, Math.floor(plot.width / 2), -2);
    return walk(hearthSide(front), front, 0.5).reached || no('unwalked');
  }

  /** The first plot that fits among points round a middle at some distances, tried nearest the bearing `prefer` first. */
  function civicNear(kind: civicOf.Civic, middle: Point, radii: readonly number[], toward: (at: Point) => Point, prefer: number, rise = 1, paths = false, clear = STORE_CLEAR) {
    const bearings = Array.from({ length: 32 }, (_, k) => prefer + (k % 2 ? 1 : -1) * Math.ceil(k / 2) * ((Math.PI * 2) / 32));
    for (const radius of radii) {
      for (const bearing of bearings) {
        const at: Point = [middle[0] + Math.cos(bearing) * radius, middle[1] + Math.sin(bearing) * radius];
        const plot = civicAt(kind, at, toward(at));
        if (civicFits(plot, rise, paths, clear)) return plot;
      }
    }
    return undefined;
  }

  /** The pad the common building last placed stands on, if its builders must cut one. */
  let padded: Pad | undefined;

  /**
   * Where no plot round a middle is level enough, the one least cut to level, nearer ones first:
   * a pad its builders cut before they lay a stone, the square's terrace at a building's size, its
   * level the plot's middling ground within the town's reach of the hearth's, steps down or up to
   * the hearth.
   */
  function padNear(kind: civicOf.Civic, middle: Point, radii: readonly number[], toward: (at: Point) => Point, prefer: number, clear = STORE_CLEAR) {
    const t = town!;
    const bearings = Array.from({ length: 32 }, (_, k) => prefer + (k % 2 ? 1 : -1) * Math.ceil(k / 2) * ((Math.PI * 2) / 32));
    let best: { plot: Plot; pad: Omit<Pad, 'shapes'>; cost: number } | undefined;
    for (const radius of radii) {
      for (const bearing of bearings) {
        const plot = civicAt(kind, [middle[0] + Math.cos(bearing) * radius, middle[1] + Math.sin(bearing) * radius], toward([middle[0] + Math.cos(bearing) * radius, middle[1] + Math.sin(bearing) * radius]));
        if (!civicFits(plot, Infinity, true, clear, true)) continue;
        const [mx, mz] = middleOf(plot);
        const [x, z] = [Math.floor(mx), Math.floor(mz)];
        const platform = Math.ceil(Math.max(plot.width, plot.depth) / 2) + 2;
        const heights: number[] = [];
        for (let dz = -platform; dz <= platform; dz++) for (let dx = -platform; dx <= platform; dx++) heights.push(groundAt(x + dx, z + dz));
        heights.sort((a, b) => a - b);
        const stand = Math.max(t.hearth[1] - CIVIC_LEVEL, Math.min(t.hearth[1] + CIVIC_LEVEL, heights[heights.length >> 1]!));
        const cells = heights.reduce((sum, h) => sum + Math.abs(h - stand), 0);
        const cost = cells + radius * 2;
        if (!best || cost < best.cost) best = { plot, pad: { x, z, platform, stand, cells }, cost };
      }
    }
    if (!best) return undefined;
    const { pad } = best;
    padded = { ...pad, shapes: terraceOf([pad.x + 0.5, pad.stand, pad.z + 0.5], groundAt, t.houses, [[t.hearth[0], t.hearth[2]]], { platform: pad.platform, hearth: false }) };
    return best.plot;
  }

  /** The ground at a column, as it will stand once the pad being cut is level. */
  const gradedAt = (x: number, z: number) => (padded && Math.max(Math.abs(x - padded.x), Math.abs(z - padded.z)) <= padded.platform ? padded.stand : groundAt(x, z));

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
    padded = undefined;
    const site = (kind: civicOf.Civic, plot: Plot | undefined) => plot && civicOf.plan(kind, { ...plot, groundAt: gradedAt }, roofOf(plot), random);
    if (what === 'well') {
      const away = t.shore ? bearing([t.shore.x, t.shore.z]) + Math.PI : 0;
      // At the square's edge, between the store piles, or a little out past them
      // On steep ground, on a cell's rise
      const radii = [SQUARE + 2.5, SQUARE + 3.5, SQUARE + 4.5, SQUARE + 6, SQUARE + 7.5];
      // Else on a pad its builders cut level
      const wider = [...radii, 14, 18, 22];
      return site('well', civicNear('well', hearth, radii, toHearth, away + 0.6, 1, true, WELL_CLEAR) ?? civicNear('well', hearth, wider, toHearth, away + 0.6, 2, true, WELL_CLEAR) ?? padNear('well', hearth, wider, toHearth, away + 0.6, WELL_CLEAR));
    }
    if (what === 'shrine') {
      const monument = needs.monument();
      const at: Point | undefined = monument && [monument.x + 0.5, monument.z + 0.5];
      if (!at || Math.hypot(at[0] - hx, at[1] - hz) > ACROSS) {
        // No monument in sight: on the rise at the town's edge, its front to the hearth
        const rise = Array.from({ length: 16 }, (_, k) => (k / 16) * Math.PI * 2).reduce((best, b) => (groundAt(Math.floor(hx + Math.cos(b) * 18), Math.floor(hz + Math.sin(b) * 18)) > groundAt(Math.floor(hx + Math.cos(best) * 18), Math.floor(hz + Math.sin(best) * 18)) ? b : best), 0);
        const radii = [12, 15, 18, 21, 24, 28, 32];
        return site('shrine', civicNear('shrine', hearth, radii, toHearth, rise, 1, true) ?? civicNear('shrine', hearth, radii, toHearth, rise, 2, true) ?? padNear('shrine', hearth, radii, toHearth, rise));
      }
      // At the monument's foot if the town can walk there, else at the town's edge on the way to it, facing it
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
    return site('smithy', civicNear('smithy', hearth, [13, 17, 21, 25, 29, 33], toHearth, random() * Math.PI * 2, 1, true));
  }

  /** The common building the town takes up next, its stock taken from the stores; or none due, or none yet in stock. */
  const unplaced = new Set<string>();
  /** Whether no stand grows within `FAR_WITHIN`, so the town builds in stone and sends far for its little timber. */
  let woodless = false;
  /** Plots no flight of steps could reach, by their corner's column. */
  const refused = new Set<number>();
  /** Why each common building due is not up yet: where its plots failed, or the stock it waits on. */
  const why: Record<string, string> = {};
  let rejected: Record<string, number> = {};
  let shortSince: number | undefined;
  /** The stock a common building waits on, which calls hands as a site's lack does. */
  let due: Record<Material, number> | undefined;
  function nextWorks(): Works | 'short' | undefined {
    const t = town!;
    const st = stores!;
    for (const [what, at] of CIVIC_AT) {
      const kinds = what === 'workshop' ? ['boatshed', 'sawpit', 'smithy'] : [what];
      if (lived() < at || unplaced.has(what) || civics.some((planned) => kinds.includes(planned.kind))) continue;
      // Short of water near enough for a well, the town waits for one before it raises the rest
      if (what === 'well' && needs.wellReach !== undefined && !(t.shore && t.shore.away <= needs.wellReach)) {
        why.well = `no water within ${needs.wellReach}`;
        break;
      }
      rejected = {};
      const planned = placeCivic(what);
      if (!planned) {
        unplaced.add(what);
        why[what] = `unplaced: ${Object.entries(rejected).sort((a, b) => b[1] - a[1]).map(([no, count]) => `${no} ${count}`).join(', ')}`;
        continue;
      }
      const bill = { ...civicOf.BILLS[planned.kind] };
      if (woodless) bill.logs = Math.min(bill.logs, LINTELS);
      if (t.roof !== Kind.thatch) [bill.stone, bill.reed] = [bill.stone + bill.reed, 0];
      if (!quarry) bill.stone = 0;
      if (MATERIALS.some((m) => st[m].count < bill[m])) {
        // Short of its stock: the builders wait for it a while, then build a house meanwhile, and wait again after
        due = bill;
        why[what] = `short at ${lived()} lived: ${MATERIALS.filter((m) => st[m].count < bill[m]).map((m) => `${m} ${st[m].count}/${bill[m]}`).join(', ')}`;
        shortSince ??= hours;
        // A dry town's well, once water comes near, waits for its stone with no house going up meanwhile
        if (hours - shortSince < WAIT_FOR_WORKS || (what === 'well' && needs.wellReach !== undefined)) return 'short';
        shortSince = undefined;
        return undefined;
      }
      [shortSince, due] = [undefined, undefined];
      why[what] = `begun on day ${days} at ${lived()} lived`;
      for (const m of MATERIALS) for (let k = 0; k < bill[m]; k++) take(st[m]);
      for (let v = -1; v <= planned.plot.depth; v++) for (let u = -1; u <= planned.plot.width; u++) t.taken.add(columnKey(...cellOf(planned.plot, u, v)));
      clearRound(middleOf(planned.plot), Math.hypot(planned.plot.width, planned.plot.depth) / 2, CLEAR.civic);
      const pad = padded?.shapes.length ? { ...padded, done: 0 } : undefined;
      if (pad) for (let dz = -pad.platform - 1; dz <= pad.platform + 1; dz++) for (let dx = -pad.platform - 1; dx <= pad.platform + 1; dx++) t.taken.add(columnKey(pad.x + dx, pad.z + dz));
      if (pad) why[what] += `, on a pad of ${pad.cells} cells cut`;
      return { planned, laid: 0, done: 0, pad };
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
  /** The houses lived in, past the one being built. */
  const lived = () => town!.houses.filter((house) => house !== site?.house && dwelt(house.plot.use ?? 'cottage')).length;

  /**
   * A site for a building the town shares that `buildings.plan` lays: of plots round the town that
   * fit and a walk reaches, the one `score` likes best; `score` undefined rules a plot out.
   */
  function raised(use: Use, score: (plot: Plot) => number | undefined): Site | undefined {
    const t = town!;
    const [hx, hz] = [t.hearth[0], t.hearth[2]];
    const found: { plot: Plot; score: number }[] = [];
    for (let tries = 0; tries < 160; tries++) {
      const angle = random() * Math.PI * 2;
      const out = SQUARE + 8 + Math.sqrt(random()) * (FOOTPRINT - SQUARE - 12);
      const plot = buildings.plan(use, { x: hx + Math.cos(angle) * out, z: hz + Math.sin(angle) * out, toward: [hx, hz], land, materials: { stone: quarry !== undefined, logs: !woodless }, neighbours: t.houses.map((house) => house.plot), style: t.style }, random);
      const rank = score(plot);
      if (rank === undefined || !fits(plot, t.taken, hx, hz)) continue;
      found.push({ plot, score: rank });
    }
    found.sort((a, b) => b.score - a.score);
    for (const { plot } of found.slice(0, 4)) {
      const front = cellOf(plot, plot.door, -2);
      if (walk(hearthSide(front), front, 0.5).reached) return siteOf(houseOf({ ...plot, courses: 0 }, groundAt, t.roof), false);
    }
    return undefined;
  }

  /** The trees standing on and round a plot, which its clearing would fell. */
  function wooded(plot: Plot) {
    let count = 0;
    for (let v = -TREES_OFF; v < plot.depth + TREES_OFF; v++) for (let u = -TREES_OFF; u < plot.width + TREES_OFF; u++) if (terrain.treeAt(...cellOf(plot, u, v)) && !felled.has(columnKey(...cellOf(plot, u, v)))) count++;
    return count;
  }

  /**
   * Where a second cluster grows: towards the woodlot, else the shore or the quarry, whichever lies
   * out past the footprint, short of it so its houses stand at its edge.
   */
  function secondPlace() {
    const t = town!;
    const [hx, hz] = [t.hearth[0], t.hearth[2]];
    const stand = woodlot ?? farStand()?.ranked[0];
    const quarried = quarry && { x: quarry.middle[0], z: quarry.middle[1] };
    for (const by of [stand, t.shore, quarried]) {
      if (!by) continue;
      const away = Math.hypot(by.x - hx, by.z - hz);
      if (away < FOOTPRINT + 10) continue;
      // At the town's near edge on the way there, so the carriers' walk out stays short
      const out = Math.min(Math.max(FOOTPRINT + 16, away - 24), FOOTPRINT + 24);
      const [ux, uz] = [(by.x - hx) / away, (by.z - hz) / away];
      return { x: Math.round(hx + ux * out), z: Math.round(hz + uz * out), by: [by.x, by.z] as Point };
    }
    return undefined;
  }
  const clustered = (c: { x: number; z: number }) => town!.houses.filter((house) => Math.hypot(middleOf(house.plot)[0] - c.x, middleOf(house.plot)[1] - c.z) < SECOND_REACH + 6).length;

  /** A site in the second cluster, its door towards the cluster's middle, a walk from the hearth. */
  function outlying(c: { x: number; z: number }): Site | undefined {
    const t = town!;
    const [hx, hz] = [t.hearth[0], t.hearth[2]];
    const found: { plot: Plot; score: number }[] = [];
    for (let tries = 0; tries < 300; tries++) {
      const angle = random() * Math.PI * 2;
      const out = 4 + Math.sqrt(random()) * (SECOND_REACH - 4);
      const plot = plotAt(c.x + Math.cos(angle) * out, c.z + Math.sin(angle) * out, c.x, c.z);
      if (!fits(plot, t.taken, hx, hz, c.x, c.z, SECOND_REACH + 6)) continue;
      const [mx, mz] = middleOf(plot);
      found.push({ plot, score: -Math.hypot(mx - c.x, mz - c.z) * 0.1 - wooded(plot) * 0.05 });
    }
    found.sort((a, b) => b.score - a.score);
    for (const { plot } of found.slice(0, 4)) {
      const front = cellOf(plot, plot.door, -2);
      if (walk(hearthSide(front), front, 0.5).reached) return siteOf(houseOf({ ...plot, walls: needs.walls ?? plot.walls, courses: 0 }, groundAt, t.roof), false);
    }
    return undefined;
  }

  function nextSite(): Site | undefined {
    const t = town!;
    const [hx, hz] = [t.hearth[0], t.hearth[2]];
    // A mill where water or wind drives one, and a chapel on the rise once the shrine stands
    const built = (use: Use) => t.houses.some((house) => house.plot.use === use) || unplaced.has(use);
    if (lived() >= MILL_AT && !built('mill')) {
      const mill = raised('mill', (plot) => (plot.mill ? 0 : undefined));
      if (mill) return mill;
      unplaced.add('mill');
    }
    if (lived() >= CHAPEL_AT && civics.some((planned) => planned.kind === 'shrine') && !built('chapel')) {
      const chapel = raised('chapel', (plot) => {
        const [mx, mz] = middleOf(plot);
        return groundAt(Math.floor(mx), Math.floor(mz)) - t.hearth[1];
      });
      if (chapel) return chapel;
      unplaced.add('chapel');
    }
    // Past a dozen houses, the next few go to a second cluster by a destination out past the footprint
    if (!second && !without.has('second') && t.houses.filter((house) => dwelt(house.plot.use ?? 'cottage')).length >= SECOND_AT) second = secondPlace();
    if (second && clustered(second) < SECOND_HOUSES) {
      const out = outlying(second);
      if (out) return out;
    }
    const found: { plot: Plot; score: number }[] = [];
    for (let tries = 0; tries < 600; tries++) {
      const angle = random() * Math.PI * 2;
      const out = FIRST[0] + Math.sqrt(random()) * (FOOTPRINT - 6 - FIRST[0]);
      const plot = plotAt(hx + Math.cos(angle) * out, hz + Math.sin(angle) * out, hx, hz);
      if (!fits(plot, t.taken, hx, hz)) continue;
      const [mx, mz] = middleOf(plot);
      const water = shoreFrom(mx, mz, 4)?.away ?? SHORE[1];
      found.push({ plot, score: -Math.hypot(mx - hx, mz - hz) * 0.1 - water * 0.04 - wooded(plot) * 0.15 });
    }
    found.sort((a, b) => b.score - a.score);
    let stalled: { plot: Plot; foot: Point } | undefined;
    for (const { plot: placed } of found.filter(({ plot }) => !refused.has(columnKey(plot.x, plot.z))).slice(0, 6)) {
      const plot = toRoute(placed);
      if (plot !== placed && !fits(plot, t.taken, hx, hz)) continue;
      const front = cellOf(plot, plot.door, -2);
      const way = walk(hearthSide(front), front, 0.5);
      if (way.reached) return siteOf(houseOf({ ...plot, walls: needs.walls ?? plot.walls, courses: 0 }, groundAt, t.roof), false);
      stalled ??= { plot, foot: cellAt(...way.line.at(-1)!) };
    }
    if (stalled) {
      const front = cellOf(stalled.plot, stalled.plot.door, -2);
      const flight = flightTo(hearthSide(front), front);
      if (!flight) {
        refused.add(columnKey(stalled.plot.x, stalled.plot.z));
        return undefined;
      }
      const s = siteOf(houseOf({ ...stalled.plot, walls: needs.walls ?? stalled.plot.walls, courses: 0 }, groundAt, t.roof), false, stalled.foot);
      s.flight = flight;
      return s;
    }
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
  /**
   * Takes a house that burnt out of the town: its household and its lights go, its cells above the
   * footing with whatever stood on them, leaving charred stumps of its corner and door posts; its
   * people lodge with the houses left, one to a house, and the rest leave the town until a house is
   * built for them. The town starts nothing for `RUIN_LIES` hours after the last house burns, then
   * builds on the footings first.
   */
  function burn(house: House) {
    const t = town!;
    const at = t.houses.indexOf(house);
    if (at < 0) return false;
    if (site?.house === house) {
      props.unscaffold();
      for (const pile of Object.values(site.piles)) pile.remove();
      site = undefined;
    }
    props.drop(house);
    doors.delete(house);
    t.houses.splice(at, 1);
    const { plot, floor } = house;
    const [min, max] = house.shapes.reduce(([lo, hi], shape) => [lo.map((v, k) => Math.min(v, shape.min[k]!)), hi.map((v, k) => Math.max(v, shape.min[k]! + shape.size[k]!))], [[Infinity, Infinity, Infinity], [-Infinity, -Infinity, -Infinity]]);
    const gone = boxShape([min[0]!, floor, min[2]!], [max[0]! - min[0]!, house.top - floor + 1, max[2]! - min[2]!], Kind.air);
    for (let y = floor; y <= house.top; y++) for (let z = min[2]!; z < max[2]!; z++) for (let x = min[0]!; x < max[0]!; x++) mark(gone, x, y, z);
    const stumps = boxShape([min[0]!, floor, min[2]!], [max[0]! - min[0]!, 3, max[2]! - min[2]!], Kind.ash);
    const [W, D] = [plot.width, plot.depth];
    for (const [u, v] of [[0, 0], [W - 1, 0], [0, D - 1], [W - 1, D - 1], [plot.door - 1, 0], [plot.door + 1, 0], [Math.floor(W / 2), D - 1]] as const) {
      const [x, z] = cellOf(plot, u, v);
      for (let y = floor; y < floor + 1 + (((x * 7 + z * 3) >>> 0) % 2); y++) mark(stumps, x, y, z);
    }
    blocks.stamp([gone, stumps]);
    groundOf(plot);
    ruins.push({ plot, at: hours });
    burntAt = hours;
    // Lodgers where there is room, one to a house; the last to have come leave
    const room = t.houses.filter((other) => other !== site?.house && dwelt(other.plot.use ?? 'cottage')).length * (PER_HOUSE + LODGERS);
    for (let n = walkers.figures.length - 1; n >= CAMP && walkers.figures.length - away.size > Math.max(room, CAMP); n--) away.add(n);
    refence();
    retask();
    return true;
  }

  /** A burnt house built again on its footing once it has lain long enough, as a new house of the same plan. */
  function ruinSite(): Site | undefined {
    const ruin = ruins.find((r) => hours - r.at >= RUIN_LIES);
    if (!ruin) return undefined;
    ruins.splice(ruins.indexOf(ruin), 1);
    const plot: Plot = { ...ruin.plot, courses: 0, kept: 0 };
    grounds.set(plot, grounds.get(ruin.plot)!);
    return siteOf(houseOf(plot, groundOf(plot), roofOf(plot)), false);
  }

  function rebuildSite(): Site | undefined {
    const t = town!;
    if (!quarry || stores!.stone.count < SPARE_STONE || lived() < REBUILD_AT || hours - rebuiltAt < REBUILD_EVERY) return undefined;
    const homes = t.houses.filter((house) => dwelt(house.plot.use ?? 'cottage'));
    const old = homes.find((house) => house.plot.walls === 'timber') ?? homes.find((house) => house.plot.walls === 'cabin');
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
    // Above the tree line, drystone and slabs: wood for the lintels and door alone
    if (woodless) bill.logs = Math.min(bill.logs, LINTELS);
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
    // A house of the second cluster wears its path to the cluster's middle, the first of them the lane from there to the hearth
    const [mx, mz] = middleOf(house.plot);
    const out = second && Math.hypot(mx - second.x, mz - second.z) < SECOND_REACH + 6 ? second : undefined;
    if (out && !out.lane) {
      out.lane = walk(cellAt(out.x, out.z), hearthSide(cellAt(out.x, out.z)), 1.5).line;
      blocks.stamp(worn([out.lane], true));
    }
    blocks.stamp(worn([walk(doorCell(house), out ? cellAt(out.x, out.z) : hearthCell(), out ? 2 : SQUARE - 0.5).line]));
    if (!s.upgrade && !without.has('people') && dwelt(house.plot.use ?? 'cottage')) {
      // Those who left after a fire come back first, from the land's edge
      for (let n = 0; n < PER_HOUSE; n++) {
        const back = Math.min(...[...away].filter((n) => !parted.has(n)));
        if (Number.isFinite(back)) away.delete(back);
        else if (walkers.figures.length < MOST) arrive(house.door);
      }
    }
    site = undefined;
    refence();
    retask();
  }

  /** Whether the town's water is beyond the reach its well needs, as a staged dry town's is: its well, if any, stands dry. */
  const dry = () => needs.wellReach !== undefined && !(town?.shore && town.shore.away <= needs.wellReach);
  /** How many carry water: a line of them while the water is far and the town has no well, or only a dry one, else one. */
  const thirst = () => (town?.shore && town.shore.away > CARRY.far && (dry() || !civics.some((planned) => planned.kind === 'well')) ? CARRY.hands : 1);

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

  /** The trees round the town clear of its plots, between `beyond` and `reach` of the hearth, one to each trunk, nearest the woodpile first. */
  const felled = new Set<number>();
  function findTrees(reach = TREES_WITHIN, beyond = 0) {
    const t = town!;
    const [hx, hz] = hearthCell();
    const found: Tree[] = [];
    for (let dz = -reach; dz <= reach; dz++) {
      for (let dx = -reach; dx <= reach; dx++) {
        const [x, z] = [hx + dx, hz + dz];
        const away = dx * dx + dz * dz;
        if (away > reach * reach || away <= beyond * beyond || !terrain.treeAt(x, z) || t.taken.has(columnKey(x, z)) || felled.has(columnKey(x, z))) continue;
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
              // A hedge or orchard on the town's land is kept
              else if (leafy(kind) && !t.taken.has(columnKey(nx, nz))) {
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

  /**
   * The woodlot the woodcutters open once the trees near the town are gone: the far tree with
   * the most others round it, its trees nearest it first, so the crew works one stand.
   */
  function openWoodlot() {
    let stand = farStand();
    if (!stand) {
      stand = farStand(REMOTE);
      woodless = true;
    }
    if (!stand) return;
    const { far } = stand;
    // The most crowded stand a woodcutter can get to
    const middle = stand.ranked.find((tree) => walk(frontOfStore('logs'), [tree.x, tree.z], 1.6, SCRAMBLE).reached);
    if (!middle) {
      // Over the passes: no way there the town knows yet
      woodlot = { x: stand.ranked[0]!.x, z: stand.ranked[0]!.z, trips: 0, beyond: true };
      retask();
      return;
    }
    far.sort((a, b) => Math.hypot(a.x - middle.x, a.z - middle.z) - Math.hypot(b.x - middle.x, b.z - middle.z));
    woodlot = { x: middle.x, z: middle.z, trips: 0 };
    trees.push(...far);
    retask();
  }
  /** The trees out past the near ones, and the one with the most others round it. */
  function farStand(reach = FAR_WITHIN) {
    const far = findTrees(reach, reach === FAR_WITHIN ? TREES_WITHIN : FAR_WITHIN);
    if (!far.length) return undefined;
    const crowds = new Map(far.map((tree) => [tree, far.filter((other) => Math.hypot(other.x - tree.x, other.z - tree.z) < 20).length]));
    const ranked = [...far].sort((a, b) => crowds.get(b)! - crowds.get(a)!);
    // A few stands apart, crowded first
    const apart = ranked.filter((tree, k) => ranked.slice(0, k).every((other) => Math.hypot(other.x - tree.x, other.z - tree.z) >= 20)).slice(0, 6);
    return { far, ranked: apart };
  }

  /** Why the woodcutters work as they do: the hands the woodpile called, the trees left near and those with no way to them, and the woodlot or why there is none. */
  function woodWhy() {
    const near = trees.filter((tree) => tree.standing).length;
    const logs = trees.filter((tree) => !tree.standing && tree.left > 0).length;
    const lot = woodlot ? `woodlot open, ${woodlot.trips} trips` : near + logs > 0 ? 'no woodlot: near trees left' : 'no woodlot: no stand within reach';
    return `hands ${hands.wood}, empty ${Math.round(emptyFor.logs)} h, ${near} standing near, ${logs} felled with logs, ${unreached} out of reach; ${lot}`;
  }
  let unreached = 0;

  /** The next tree a woodcutter may work, its way to the woodpile, and who works it; or none. */
  function treeFor(n: number) {
    if (!woodlot && !trees.some((tree) => tree.standing || tree.left > 0)) openWoodlot();
    for (const tree of trees) {
      if ((!tree.standing && tree.left <= 0) || (tree.by !== undefined && tree.by !== n)) continue;
      const out = Math.hypot(tree.x - town!.hearth[0], tree.z - town!.hearth[2]) > TREES_WITHIN;
      const way = walk(frontOfStore('logs'), [tree.x, tree.z], 1.6, out ? SCRAMBLE : 1);
      if (!way.reached) {
        // No way to it: leave it be
        tree.standing = false;
        tree.left = 0;
        unreached++;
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
    // Near where a staged toy sets it, else in a ring round the hearth
    const near = needs.quarryNear;
    const [cx, cz, reach] = near ? [Math.floor(near.x), Math.floor(near.z), 12] : [hx, hz, STONE_WITHIN];
    let best: { x: number; z: number; d: Point; score: number } | undefined;
    for (let dz = -reach; dz <= reach; dz += 2) {
      for (let dx = -reach; dx <= reach; dx += 2) {
        const out = Math.hypot(dx, dz);
        if ((!near && out < SQUARE + 10) || out > reach) continue;
        const [x, z] = [cx + dx, cz + dz];
        // A staged quarry keeps its bench off the water
        if (near && [[0, 0], [6, 0], [-6, 0], [0, 6], [0, -6]].some(([sx, sz]) => wet(x + sx!, z + sz!))) continue;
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
  /**
   * Sows the `n`th strip of the fields' block: the first where a strip fits out past the houses,
   * each next one beside the last along its long side, so the strips read as one block with a
   * shared edge; each a stage on from the last, so the block shows tilled earth, crop and stubble.
   * Given a shore, it sows a strip of the margin's block beside it instead, all sown at once.
   */
  function sowField(n: number, shore?: Point, garden = false) {
    const t = town!;
    const [hx, hz] = hearthCell();
    /** A strip's cells with its corner at a column, if it lies on gentle dry ground clear of the town. */
    const stripAt = (cx: number, cz: number, w: number, l: number) => {
      const cells: V3[] = [];
      let [low, high] = [Infinity, -Infinity];
      // Clear of houses and the quarry by GAP, as plots keep off fields; of paths and trees by one
      for (let dz = -GAP; dz < l + GAP; dz++) {
        for (let dx = -GAP; dx < w + GAP; dx++) {
          const [x, z] = [cx + dx, cz + dz];
          const key = columnKey(x, z);
          const inside = dx >= 0 && dz >= 0 && dx < w && dz < l;
          // Only another strip of the block may stand in its margin
          if (t.taken.has(key) && (inside || !fields.some((field) => field.cells.some(([fx, , fz]) => fx === x && fz === z)))) return undefined;
          if (dx < -1 || dz < -1 || dx > w || dz > l) continue;
          if (trodden.has(key) || (fence.has(key) && !t.taken.has(key)) || terrain.treeAt(x, z) || Math.hypot(x - hx, z - hz) > FOOTPRINT + 30) return undefined;
          if (dx < 0 || dz < 0 || dx >= w || dz >= l) continue;
          const h = groundAt(x, z);
          if (h <= SEA + 1 || wet(x, z)) return undefined;
          [low, high] = [Math.min(low, h), Math.max(high, h)];
          cells.push([x, h, z]);
        }
      }
      return high - low > 2 ? undefined : cells;
    };
    const tries: [number, number, number, number, number][] = [];
    let laid = shore || garden ? margin : block;
    if (garden) {
      for (let k = 0; k < 400; k++) {
        const angle = random() * Math.PI * 2;
        const out = GARDEN[0] + (k / 400) * (GARDEN[1] - GARDEN[0]);
        const [w, l] = random() < 0.5 ? [MARGIN_FIELD[0], MARGIN_FIELD[1]] : [MARGIN_FIELD[1], MARGIN_FIELD[0]];
        tries.push([Math.round(hx + Math.cos(angle) * out - w / 2), Math.round(hz + Math.sin(angle) * out - l / 2), w, l, 0]);
      }
      laid = undefined;
    } else if (laid) {
      const { cx, cz, w, l } = laid;
      // Beside the strips laid, on either side of the block
      for (const side of [laid.hi + 1, laid.lo - 1]) tries.push(w < l ? [cx + side * w, cz, w, l, side] : [cx, cz + side * l, w, l, side]);
    } else if (shore) {
      // Narrow strips a few cells off the water, nearest first
      for (let k = 0; k < 400; k++) {
        const angle = random() * Math.PI * 2;
        const out = 3 + (k / 400) * 14;
        const [w, l] = random() < 0.5 ? [MARGIN_FIELD[0], MARGIN_FIELD[1]] : [MARGIN_FIELD[1], MARGIN_FIELD[0]];
        tries.push([Math.round(shore[0] + Math.cos(angle) * out - w / 2), Math.round(shore[1] + Math.sin(angle) * out - l / 2), w, l, 0]);
      }
    } else {
      for (let k = 0; k < 400; k++) {
        const angle = random() * Math.PI * 2;
        const out = FIELDS_OUT[0] + random() * (FIELDS_OUT[1] - FIELDS_OUT[0]);
        const [w, l] = random() < 0.5 ? [FIELD[0], FIELD[1]] : [FIELD[1], FIELD[0]];
        tries.push([Math.round(hx + Math.cos(angle) * out - w / 2), Math.round(hz + Math.sin(angle) * out - l / 2), w, l, 0]);
      }
    }
    for (const [cx, cz, w, l, side] of tries) {
      const cells = stripAt(cx, cz, w, l);
      if (!cells) continue;
      const middle: Point = [cx + w / 2, cz + l / 2];
      // Its farmer works from the edge facing the hearth
      const toward = Math.abs(hx - middle[0]) > Math.abs(hz - middle[1]) ? [Math.sign(hx - middle[0]), 0] : [0, Math.sign(hz - middle[1])];
      const edge: Point = [Math.floor(middle[0] + toward[0]! * (w / 2 + 0.6)), Math.floor(middle[1] + toward[1]! * (l / 2 + 0.6))];
      if (!walk(hearthSide(edge), edge, 0.5).reached) continue;
      laid ??= { cx, cz, w, l, lo: 0, hi: 0 };
      [laid.lo, laid.hi] = [Math.min(laid.lo, side), Math.max(laid.hi, side)];
      if (shore) margin = laid;
      else if (!garden) block = laid;
      for (const [x, , z] of cells) t.taken.add(columnKey(x, z));
      // Each strip a stage on from the last: tilled, in leaf, sown, stubble
      const stage = shore ? Field.sown : [Field.tilled, Field.leaf, Field.sown, Field.stubble][n % 4]!;
      const crop = without.has('fields') ? undefined : props.crop(cells, w > l);
      crop?.stage(stage);
      fields.push({ cells, middle, edge, crop, stage, since: hours - (stage === Field.leaf ? GROWS[0] : 0), baskets: 0, margin: shore !== undefined });
      return shapeOver(cells.map(([x, y, z]) => [x, y - 1, z]), Kind.soil, Mode.coat);
    }
    return undefined;
  }

  /**
   * Encloses the fields' block: a low hedge two cells wide round its sides away from the hearth,
   * a cell off the strips, and an orchard at its end, trees in rows five apart, where the land lets.
   */
  function enclose(): Shape[] {
    if (!block) return [];
    const t = town!;
    const { cx, cz, w, l, lo, hi } = block;
    const [x0, z0, x1, z1] = w < l ? [cx + lo * w, cz, cx + (hi + 1) * w, cz + l] : [cx, cz + lo * l, cx + w, cz + (hi + 1) * l];
    const [hx, hz] = hearthCell();
    const free = (x: number, z: number) => {
      const key = columnKey(x, z);
      return !t.taken.has(key) && !trodden.has(key) && !fence.has(key) && !terrain.treeAt(x, z) && groundAt(x, z) > SEA + 1;
    };
    // The orchard beyond whichever end lies away from the hearth
    const ends = w < l ? [[x1 + 3, z0], [x0 - 3 - ORCHARD, z0]] : [[x0, z1 + 3], [x0, z0 - 3 - ORCHARD]];
    ends.sort((a, b) => Math.hypot(b[0]! + ORCHARD / 2 - hx, b[1]! + ORCHARD / 2 - hz) - Math.hypot(a[0]! + ORCHARD / 2 - hx, a[1]! + ORCHARD / 2 - hz));
    const trunks: V3[] = [];
    const crowns: V3[] = [];
    for (const [ox, oz] of ends) {
      const spots: [number, number][] = [];
      for (let dz = 2; dz < ORCHARD; dz += ORCHARD_STEP) for (let dx = 2; dx < ORCHARD; dx += ORCHARD_STEP) spots.push([ox! + dx + ((dz / ORCHARD_STEP) % 2) * 2, oz! + dz]);
      const fit = spots.filter(([x, z]) => [-1, 0, 1].every((dx) => [-1, 0, 1].every((dz) => free(x + dx, z + dz))));
      if (fit.length < spots.length * 0.75 || without.has('orchard')) continue;
      for (const [x, z] of fit) {
        const g = groundAt(x, z);
        trunks.push([x, g, z], [x, g + 1, z]);
        for (let dz = -1; dz <= 1; dz++) for (let dx = -1; dx <= 1; dx++) crowns.push([x + dx, g + 2, z + dz]);
        crowns.push([x, g + 3, z]);
        for (let dz = -1; dz <= 1; dz++) for (let dx = -1; dx <= 1; dx++) t.taken.add(columnKey(x + dx, z + dz));
        enclosed.add(columnKey(x, z));
      }
      orchard = fit;
      break;
    }
    // The hedge: two cells wide, a cell off the strips, on each side but the one towards the hearth
    const across = (z: number) => Array.from({ length: x1 - x0 + 6 }, (_, n): [number, number] => [x0 - 3 + n, z]);
    const down = (x: number) => Array.from({ length: z1 - z0 + 6 }, (_, n): [number, number] => [x, z0 - 3 + n]);
    const sides = [
      { mid: [x0 - 2.5, (z0 + z1) / 2], run: [...down(x0 - 2), ...down(x0 - 3)] },
      { mid: [x1 + 1.5, (z0 + z1) / 2], run: [...down(x1 + 1), ...down(x1 + 2)] },
      { mid: [(x0 + x1) / 2, z0 - 2.5], run: [...across(z0 - 2), ...across(z0 - 3)] },
      { mid: [(x0 + x1) / 2, z1 + 1.5], run: [...across(z1 + 1), ...across(z1 + 2)] },
    ];
    const toHearth = (side: (typeof sides)[number]) => Math.hypot(side.mid[0]! - hx, side.mid[1]! - hz);
    const nearest = sides.reduce((best, side) => (toHearth(side) < toHearth(best) ? side : best));
    const hedge: V3[] = [];
    for (const side of sides) {
      if (side === nearest || without.has('hedges')) continue;
      for (const [x, z] of side.run) {
        if (!free(x, z)) continue;
        const g = groundAt(x, z);
        hedge.push([x, g, z]);
        // Here and there a bush stands a cell taller
        if ((((x * 7 + z * 13) % 5) + 5) % 5 === 0) hedge.push([x, g + 1, z]);
        t.taken.add(columnKey(x, z));
        enclosed.add(columnKey(x, z));
      }
    }
    return [shapeOver(hedge, Kind.leaf, Mode.all), shapeOver(trunks, Kind.wood, Mode.all), shapeOver(crowns, Kind.leaf, Mode.all)].filter((shape): shape is Shape => shape !== undefined);
  }

  /** Moves the fields on: sown ones leaf and ripen with the hours. */
  function grow() {
    for (const field of fields) {
      if (field.withered) continue;
      const age = hours - field.since;
      const stage = field.stage === Field.sown && age >= GROWS[0] ? Field.leaf : field.stage === Field.leaf && age >= GROWS[0] + GROWS[1] ? Field.ripe : field.stage;
      if (stage === field.stage) continue;
      field.stage = stage;
      field.crop?.stage(stage);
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
    const count = walkers.figures.length - away.size;
    const roles: Role[] = [];
    if (site || works) {
      const builders = crew();
      const carriers = site ? Math.min(3, Math.max(2, Math.floor(count / 5))) : 0;
      for (let n = 0; n < builders; n++) roles.push('build');
      for (let n = 0; n < carriers; n++) roles.push('carry');
    }
    const shop = workshop();
    const open: Record<Role, boolean> = {
      build: false,
      carry: false,
      wood: trees.some((tree) => tree.standing || tree.left > 0) || woodlot?.beyond === true,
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
    // The trades the building calls for first, each up to as many hands as its store calls for: a farmer to each field, a hauler for each mason so the stone cut reaches the town, as many at the workshop as it has places
    const trades: Role[] = ['wood', 'mason', 'water', 'haul', 'water', 'farm', 'water', 'reed', 'wood', 'mason', 'haul', 'farm', 'craft', 'fish', 'water', 'reed', 'wood', 'mason', 'haul', 'farm', 'craft', 'hearth', 'errand', 'fish', 'wood', 'mason', 'haul', 'farm', 'reed', 'wood', 'mason', 'haul', 'hearth', 'errand', 'errand'];
    const most: Partial<Record<Role, number>> = { farm: fields.length, wood: hands.wood, reed: hands.reed, mason: hands.mason, haul: hands.mason, craft: shop?.stands.length ?? 0, water: hands.water };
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
    if (phase === 'trade') {
      // Out along the way in file with a load, or home along it with what came back, at one pace
      const { line, carry, home } = trips.get(n)!;
      const start = home ? [] : walk(from, cellAt(...line[0]!), 0.5, SCRAMBLE).line;
      const [end, before] = [line.at(-1)!, line.at(-2) ?? line[0]!];
      return { kind: 'stand', line: [...start, ...line], face: [end[0] * 2 - before[0], end[1] * 2 - before[1]], working: false, carry, pace: PARTY_PACE };
    }
    if (phase === 'party') {
      // In file at the start of the way, then off along it together at one pace
      const { gather, line, carry, going } = leaving.get(n)!;
      const ahead = line[1] ?? line[0]!;
      if (!going) return { kind: 'stand', line: [...walk(from, cellAt(...gather), 0.5, SCRAMBLE).line, gather], face: ahead, working: false, carry };
      const end = line.at(-1)!;
      return { kind: 'stand', line, face: [end[0] * 2 - (line.at(-2) ?? ahead)[0], end[1] * 2 - (line.at(-2) ?? ahead)[1]], working: false, carry, pace: PARTY_PACE };
    }
    if (parted.has(n)) return { kind: 'stand', line: [[figure.x, figure.z]], face: [figure.x + 1, figure.z], working: false, carry: 'none', inside: true };
    if (phase === 'away') {
      // Out of the town the way they came, past its land, and gone
      const [ax, az] = [figure.x - hx, figure.z - hz];
      const off = Math.hypot(ax, az) || 1;
      const gone: Point = [hx + (ax / off) * (FOOTPRINT + 12), hz + (az / off) * (FOOTPRINT + 12)];
      return { kind: 'stand', line: [...walk(from, cellAt(...gone), 1, SCRAMBLE).line, gone], face: gone, working: false, carry: 'none', inside: true };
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
    if (phase === 'watch') {
      // Tending the fire late, upwind of its smoke, a lantern by them
      const angle = Math.atan2(-DRIFT[1], -DRIFT[0]) + 0.4;
      const spot: Point = [hx + Math.cos(angle) * 1.9, hz + Math.sin(angle) * 1.9];
      return { kind: 'stand', line: [...walk(from, cellAt(...spot), 0.5).line, spot], face: [hx, hz], working: true, carry: 'none' };
    }
    if (phase === 'meal') return { ...(ring(n, count, 3.6) as walkersOf.Stand), working: false, carry: 'basket' };
    if (phase === 'errand' && t.houses.length) {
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
      const step = s.flight?.cells[0];
      if (step) {
        // Cutting the way up: round the next step, picks swinging
        const spot: Point = [step.x + 0.5 + ((builder % 2) - 0.5) * 1.6, step.z + 0.5 + (builder > 1 ? 1.2 : -1.2)];
        return { kind: 'stand', line: [...walk(from, cellAt(...spot), 1.5).line, spot], face: [step.x + 0.5, step.z + 0.5], working: true, carry: 'pick' };
      }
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
      const stocked = short.filter((m) => st[m].count > held[m] || (m === 'stone' && quarry && quarry.rim.count > 0));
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
      // With the stone pile empty, a carrier brings stones to the site straight from the quarry's rim, by barrow where the way is in its reach
      const rim = m === 'stone' && st.stone.count === 0 && quarry && quarry.rim.count > 0 ? quarry : undefined;
      const rimLine = rim && [...walk(frontOf(s.house), rim.rimAt, 1.5).line].reverse();
      const by = rimLine && hauled(rimLine);
      if (rim && rimLine && by?.carry === 'barrow') {
        const line = rimLine;
        let load = 0;
        return {
          kind: 'shuttle',
          line,
          lead: lead(line),
          out: by.carry,
          home: 'none',
          pick: () => {
            const wanted = aheadOf(s).stone - s.delivered.stone - s.coming.stone;
            if (site !== s || quarry !== rim || st.stone.count > 0 || wanted <= 0) {
              pending.add(n);
              return false;
            }
            load = 0;
            while (load < Math.min(by.most, wanted) && take(rim.rim)) load++;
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
            while (load < Math.min(CARRIED, wanted) && st[m].count > held[m] && take(st[m])) load++;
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
    const lot = woodlot;
    if (role === 'wood' && roomIn(st.logs) && lot?.beyond && !trees.some((tree) => tree.standing || tree.left > 0)) {
      // As far towards the far stand as the way goes, then on out of the town's sight, back after the rest of the walk there and home
      const way = walk(frontOfStore('logs'), [lot.x, lot.z], 1.6, SCRAMBLE);
      const end = way.line.at(-1)!;
      const rest = Math.hypot(lot.x - end[0], lot.z - end[1]);
      let load = 0;
      return {
        kind: 'shuttle',
        line: [...way.line].reverse(),
        lead: lead([...way.line].reverse()),
        out: 'log',
        home: 'axe',
        tool: 'axe',
        face: [lot.x + 0.5, lot.z + 0.5],
        work: WORK.fell + Math.min((rest * 2) / WALK_PACE, FETCH_MOST),
        pick: () => {
          if (!roomIn(st.logs) || woodlot !== lot) {
            pending.add(n);
            return false;
          }
          load = LOGS_A_TRIP;
          return true;
        },
        drop: () => {
          for (let k = 0; k < load; k++) give(st.logs);
          flow.logs += load;
          if (++lot.trips === TRACK_AFTER) {
            lot.track = way.line;
            blocks.stamp(worn([lot.track], true));
          }
        },
      };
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
            flow.logs += load;
            // Trips home from the woodlot wear a track to it
            if (woodlot && Math.hypot(tree.x - t.hearth[0], tree.z - t.hearth[2]) > TREES_WITHIN && ++woodlot.trips === TRACK_AFTER) {
              woodlot.track = walk(frontOfStore('logs'), [woodlot.x, woodlot.z], 1.6, SCRAMBLE).line;
              blocks.stamp(worn([woodlot.track], true));
            }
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
            flow.cut++;
            return true;
          }
          // Cut out: the next outcrop
          quarry = findQuarry();
          refence();
          pending.add(n);
          return false;
        },
        // A cell of rock dresses into two stones
        drop: () => {
          for (let k = 0; k < STONES_A_CELL; k++) give(q.rim);
        },
      };
    }
    if (role === 'haul' && quarry && roomIn(st.stone)) {
      const q = quarry;
      const line = [...walk(frontOfStore('stone'), q.rimAt, 1.5).line].reverse();
      const by = hauled(line, true);
      let load = 0;
      return {
        kind: 'shuttle',
        line,
        lead: lead(line),
        out: by.carry,
        home: 'none',
        pick: () => {
          if (!roomIn(st.stone) || quarry !== q) {
            pending.add(n);
            return false;
          }
          load = 0;
          while (load < by.most && take(q.rim)) load++;
          return load > 0;
        },
        drop: () => {
          for (let k = 0; k < load; k++) give(st.stone);
          flow.hauled += load;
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
      const field = fields.filter((one) => !one.withered)[roles.slice(0, n).filter((r) => r === 'farm').length];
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
                field.crop?.stage(Field.stubble);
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
            field.crop?.stage(field.stage);
            return 'again';
          },
          drop: () => give(kept),
          lost: () => field.baskets++,
        };
      }
    }
    const well = civics.find((planned) => planned.kind === 'well');
    if (role === 'water' && well && !dry() && t.houses.length) {
      // From the well to a door with a full bucket, drawing it first
      const door = t.houses[(n * 3 + days) % t.houses.length]!;
      const at = well.stands[0]!.at;
      const line = [at, ...walk(cellAt(...at), doorCell(door)).line];
      return { kind: 'shuttle', line, lead: lead(line), out: 'bucket', home: 'yoke', work: 7, face: middleOf(well.plot) };
    }
    if (role === 'water' && t.shore) {
      const shore = walk(hearthSide([t.shore.x, t.shore.z]), [t.shore.x, t.shore.z], 1.5).line;
      // They set out from the hearth together, in file, and keep one pace to the shore and back
      return { kind: 'shuttle', line: shore, lead: walk(from, cellAt(...shore[0]!)).line, out: 'yoke', home: 'bucket', work: PARTY.pour, rest: PARTY.fill, pace: PARTY.pace, pick: () => setsOut(n, roles) };
    }
    // Nothing for their trade to do now: they look again in a while
    if (role !== 'hearth' && role !== 'errand') idle.add(n);
    if (role !== 'hearth' && n % 2 === 0 && t.houses.length) {
      const door = t.houses[(n * 7) % t.houses.length]!;
      return { kind: 'shuttle', line: walk(doorCell(door), hearthCell(), SQUARE - 0.5).line, lead: walk(from, doorCell(door)).line, out: figure.seed < 0.5 ? 'basket' : 'none', home: 'none' };
    }
    return ring(n, count);
  }

  /** Takes a quarry's cut, its stand and rim, and two cells round them, out of the land plots and fields may use. */
  function claim(q: Quarry) {
    for (const [x, z] of [...q.cells.map(([x, , z]) => [x, z] as Point), q.stand, q.rimAt, ...q.heap]) for (let dz = -2; dz <= 2; dz++) for (let dx = -2; dx <= 2; dx++) town!.taken.add(columnKey(x + dx, z + dz));
  }

  /** A person's house: three to a house in the order they came, the rest a lodger to each in turn; while theirs is built on, the next one lived in. */
  function homeOf(n: number) {
    const all = town!.houses.filter((house) => dwelt(house.plot.use ?? 'cottage'));
    const own = Math.floor(n / PER_HOUSE) < all.length ? Math.floor(n / PER_HOUSE) : n - PER_HOUSE * all.length;
    for (let k = 0; k < all.length; k++) {
      const house = all[(own + k) % all.length]!;
      if (house !== site?.house) return house;
    }
    return undefined;
  }

  /** The stall person `n` keeps on a market day, or -1: the last to come keep them, so the builders keep building. */
  const stallOf = (n: number) => n - (walkers.figures.length - stallsAt.length);

  /** What person `n` is about at an hour, from the day's turns, their draws and their house's bedtime. */
  function phaseOf(n: number, hour: number): Phase {
    if (trips.has(n)) return 'trade';
    if (leaving.has(n)) return 'party';
    if (away.has(n)) return 'away';
    const [a, b, c, e, f] = turns[n]!;
    const home = homeOf(n);
    const bed = home ? bedtimeOf(home) : 22.5;
    if (marketDay && stallOf(n) >= 0 && hour >= MARKET[0] - 0.6 && hour < MARKET[1] + 0.2 * stallOf(n)) return 'stall';
    // Up past midnight, the last household's first keeping the fire
    if (bed > 24 && hour < bed - 24) return n === watcher ? 'watch' : 'home';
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
    if (n === watcher && hour >= TURNS.gathered[1]) return 'watch';
    if (n % 8 === 5 && hour >= 20 && hour < 22.5) return 'errand';
    if (f! < GATHER && hour < within(TURNS.gathered, f! / GATHER)) return 'gather';
    return 'home';
  }

  /** When a house goes to bed, as `BEDTIMES` has it: the houses in the order of their draws, spread evenly. */
  function bedtimeOf(house: House) {
    const lived = town!.houses.filter((other) => other !== site?.house).sort((a, b) => drawOf(a) - drawOf(b));
    const place = lived.length > 1 ? lived.indexOf(house) / (lived.length - 1) : 0.5;
    const k = BEDTIMES.findIndex(([at]) => at >= place);
    if (k <= 0) return BEDTIMES[0][1];
    const [[a, from], [b, to]] = [BEDTIMES[k - 1]!, BEDTIMES[k]!];
    return from + ((to - from) * (place - a)) / (b - a);
  }
  /** Who keeps the fire late: the first person of the house that goes to bed last; or none. */
  let watcher = -1;
  function watcherOf() {
    const last = town!.houses.filter((house) => house !== site?.house).reduce<House | undefined>((best, house) => (!best || bedtimeOf(house) > bedtimeOf(best) ? house : best), undefined);
    return last ? walkers.figures.findIndex((_, n) => homeOf(n) === last) : -1;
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
    woodless = !trees.length && !farStand();
    // The square cleared of trees first, then the way to water, so the first houses keep off it as later ones keep off every path
    clearRound([t.hearth[0], t.hearth[2]], SQUARE + 3, CLEAR.plot);
    refence();
    if (t.shore) t.shoreWay = walk(hearthSide([t.shore.x, t.shore.z]), [t.shore.x, t.shore.z], 1.5).line;
    const shoreWorn = worn([t.shoreWay], true);
    // The quarry before the houses, which keep off it and build of wood without it
    quarry = findQuarry();
    if (quarry) claim(quarry);
    firstHouses();
    // A town of stone sets more hands to its quarry from the first
    if (quarry && t.houses.some((house) => house.plot.walls === 'stone' || house.plot.walls === 'mixed')) hands.mason = HANDS;
    for (const house of t.houses) clearRound(middleOf(house.plot), Math.hypot(house.plot.width, house.plot.depth) / 2, CLEAR.plot);
    refence();
    const sown: Shape[] = [];
    // A party's first strip is a garden by the hearth, in leaf already from the seed it brought
    if (options.party) {
      const garden = sowField(1, undefined, true);
      if (garden) sown.push(garden);
      hands.wood = HANDS;
    }
    for (let n = 0; n < FIELDS; n++) {
      const field = sowField(n);
      if (field) sown.push(field);
      refence();
    }
    sown.push(...enclose());
    refence();
    // The trees left standing round the town, the cleared ones' stacks first
    trees = [...trees.filter((tree) => !tree.standing), ...findTrees()];
    if (woodless) {
      openWoodlot();
      hands.wood = HANDS;
    }
    findShore();
    hands.water = thirst();
    const brought = options.party?.stores ?? {};
    stores = {
      logs: store(ROOM.logs, brought.logs ?? START.logs, props.pile('logs', t.spots.logs.at, t.spots.logs.alongX, ROOM.logs)),
      stone: store(ROOM.stone, brought.stone ?? (quarry ? START.stone : 0), props.pile('stone', t.spots.stone.at, t.spots.stone.alongX, ROOM.stone)),
      reed: store(ROOM.reed, brought.reed ?? (t.roof === Kind.thatch ? START.reed : 0), props.pile('reed', t.spots.reed.at, t.spots.reed.alongX, ROOM.reed)),
      food: store(ROOM.food, brought.food ?? START.food, props.pile('food', t.spots.food.at, t.spots.food.alongX, ROOM.food)),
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
    const arriving = options.party?.people ?? PEOPLE;
    for (let n = 0; n < arriving; n++) {
      const angle = (n / arriving) * Math.PI * 2;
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
    /** What it draws in colour only, casting no shadow: the houses' stand-ins and window panes, and the fields' crops. */
    unshadowed: [props.outer, props.crops],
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
      // A woodpile, reed rack or stone pile the building waits on that stays empty half a day calls another hand to it, until it fills
      const wanted = (m: Material) => (site !== undefined && site.bill[m] > site.delivered[m]) || (works !== undefined && civicOf.BILLS[works.planned.kind][m] > 0);
      for (const [stock, role] of [['logs', 'wood'], ['reed', 'reed'], ['stone', 'mason']] as const) {
        const count = stores![stock].count;
        // Empty while the building wants it, a site held up for it, or a common building waiting on it
        const held = site !== undefined && !site.foot && lacking(site) === stock;
        const waited = (count <= EMPTY[0] && wanted(stock)) || held || (due !== undefined && count < due[stock]);
        emptyFor[stock] = waited ? emptyFor[stock] + (passed < 1 ? passed : 0) : count >= EMPTY[1] ? 0 : emptyFor[stock];
        if (hands[role] < ((role === 'wood' && woodlot) || role === 'mason' ? PRESSED : HANDS) && emptyFor[stock] >= EMPTY_FOR) {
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
      if (dark) watcher = watcherOf();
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
        // Above the tree line, the town keeps looking for a stand as the land round it comes in
        if (woodless && !woodlot && (seekWoodIn -= THINK) <= 0) {
          seekWoodIn = SEEK_STONE;
          openWoodlot();
        }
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
        if (!site && !works && growing && hours - burntAt >= RUIN_LIES) {
          // A common building when the town has grown to it, then a house rebuilt when stone is spare, else a new one
          const next = nextWorks();
          if (next && next !== 'short') {
            works = next;
            if (!works.pad) layWorks(works);
            refence();
            retask();
          } else if (next !== 'short') {
            // A party's town fills its woodpile after its first house, before it builds another, while
            // trees or a woodlot it can walk to will fill it; it raises no house before the first,
            // round the gable it carried, which its founding lays
            const stocking = options.party && (!t.houses.length || (woodComes() && stores!.logs.count < WOODPILE));
            site = stocking ? undefined : (ruinSite() ?? rebuildSite() ?? nextSite());
            full = !stocking && !site;
            if (site && !site.foot) begin(site);
            if (site) retask();
          }
        } else if (site?.foot && !site.flight && !blocks.working) {
          // The flight cut: does a walk reach the plot now? If not, steps on to what still stands in the way, or another plot
          const { plot } = site.house;
          const front = cellOf(plot, plot.door, -2);
          if (walk(hearthSide(front), front, 0.5).reached) {
            begin(site);
            retask();
          } else {
            site.flight = flightTo(hearthSide(front), front);
            if (!site.flight?.cells.length) {
              refused.add(columnKey(plot.x, plot.z));
              site = undefined;
              retask();
            }
          }
        }
      }
      if (site?.flight && !dark) {
        // The builders cut their way up first, a column at a time
        const { flight } = site;
        let working = 0;
        for (let n = 0; n < crew(); n++) if (walkers.standing(n)) working++;
        flight.done += dt * working;
        const next = flight.cells[0];
        if (next && flight.done >= CUT * Math.abs(next.to - next.from)) {
          flight.done = 0;
          stepOf(flight.cells.shift()!);
          if (!flight.cells.length) site.flight = undefined;
          retask();
        }
      }
      if (works && !dark) {
        const builders = crew();
        let working = 0;
        for (let n = 0; n < builders; n++) if (walkers.standing(n)) working++;
        if (works.pad) {
          // On a slope its pad first, cut and built up level as the steps are
          works.pad.done += dt * working;
          if (works.pad.done >= CUT * works.pad.cells) {
            blocks.stamp(works.pad.shapes);
            works.pad = undefined;
            layWorks(works);
          }
        } else {
          works.done += (dt * working) / LAYER;
          if (works.done >= 1) {
            works.done -= 1;
            layWorks(works);
          }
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
      // The party sets out once all of it stands in file
      if (leaving.size && [...leaving].some(([, one]) => !one.going) && [...leaving.keys()].every((n) => phases[n] === 'party' && walkers.standing(n))) {
        for (const [n, one] of leaving) {
          one.going = true;
          pending.add(n);
        }
      }
      // The ways out to other towns worn in where the volume holds them now
      if (wearing.length && (wearIn -= dt) <= 0) {
        wearIn = 1;
        const runs: Point[][] = [];
        for (const line of wearing) {
          let run: Point[] = [];
          for (const point of line) {
            const [x, z] = cellAt(...point);
            const fresh = blocks.holds(x, z) && !wornWay.has(columnKey(x, z));
            if (fresh) run.push(point);
            if (!fresh && run.length) {
              runs.push(run);
              run = [];
            }
          }
          if (run.length) runs.push(run);
        }
        for (const run of runs) for (const point of run) wornWay.add(columnKey(...cellAt(...point)));
        const shapes = runs.length ? worn(runs, true) : [];
        if (shapes.length) blocks.stamp(shapes);
      }
      let tasked = 0;
      for (const n of pending) {
        if (tasked++ >= TASKS_A_FRAME) break;
        pending.delete(n);
        walkers.assign(n, taskOf(n), false);
        const trip = trips.get(n);
        if (trip) trip.set = true;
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

    /**
     * Takes a house that burnt down out of the town, as a fire that burns it through tells: its
     * household and lights go, charred stumps stand on its footing, its people lodge with the houses
     * left or leave, and the town builds on the footing again later. Says whether it was the town's.
     */
    burn: (house: House) => (town ? burn(house) : false),

    /**
     * Tells the town the standing water changed, as a tarn's settling does: it finds its shore
     * again, how many fetch water, and every way round or across the water.
     */
    watered() {
      const t = town;
      if (!t) return;
      t.shore = shoreFrom(t.hearth[0], t.hearth[2]);
      t.shoreWay = t.shore ? walk(hearthSide([t.shore.x, t.shore.z]), [t.shore.x, t.shore.z], 1.5).line : [];
      // The reed and the fishing go to the new shore too
      findShore();
      // The margin's strips wither with the water gone beyond the well's reach, and are sown again when it comes back
      for (const field of fields) {
        if (!field.margin || field.withered === dry()) continue;
        field.withered = dry();
        [field.stage, field.since, field.baskets] = [field.withered ? Field.stubble : Field.tilled, hours, 0];
        field.crop?.stage(field.stage);
      }
      // Water within the well's reach greens its margin with strips
      if (!margin && needs.margin && needs.wellReach !== undefined && t.shore && t.shore.away <= needs.wellReach) {
        const sown: Shape[] = [];
        for (let k = 0; k < needs.margin; k++) {
          const strip = sowField(fields.length, [t.shore.x, t.shore.z]);
          if (strip) sown.push(strip);
        }
        if (sown.length) blocks.stamp(sown);
      }
      hands.water = thirst();
      refence();
      retask();
    },

    /** The walk from the hearth to a point, over the land as far as the town's walks search, keeping to `keep`'s columns, and whether it gets there. */
    wayTo(goal: Point, keep?: (x: number, z: number) => boolean) {
      if (!town) return undefined;
      const to = cellAt(...goal);
      const from = hearthSide(to);
      // A long way searches the land between its ends, wide enough to go round a ridge or a lake
      const middle: Point = [Math.round((from[0] + to[0]) / 2), Math.round((from[1] + to[1]) / 2)];
      const reach = Math.ceil(Math.max(Math.abs(to[0] - from[0]), Math.abs(to[1] - from[1])) / 2 + Math.hypot(to[0] - from[0], to[1] - from[1]) * 0.3 + 24);
      // What keeps the way is asked once a column in a search
      const kept = new Map<number, boolean>();
      const out = keep && ((x: number, z: number) => {
        const key = columnKey(x, z);
        let k = kept.get(key);
        if (k === undefined) kept.set(key, (k = keep(x, z)));
        return !k;
      });
      return wayBetween(from, (x, z) => Math.hypot(x - to[0], z - to[1]) <= 2.5, to, middle, reach, heightAt, out ? (x, z) => blocked(x, z) || out(x, z) : blocked);
    },
    /**
     * Sends people out along `line` in file to another town, each with what they carry, from those
     * still about the town; says who went, or nothing when too few are free.
     */
    carry(line: walkersOf.Line, carries: readonly walkersOf.Carry[]) {
      const going: number[] = [];
      for (let n = walkers.figures.length - 1; n >= CAMP && going.length < carries.length; n--) if (!away.has(n) && !leaving.has(n) && !trips.has(n)) going.push(n);
      if (going.length < carries.length) return undefined;
      const length = lineLength(line);
      going.forEach((n, k) => {
        trips.set(n, { line: lineBetween(line, 0, length - k * FILE), carry: carries[k]!, home: false, set: false });
        pending.add(n);
      });
      return going;
    },
    /** Turns carriers home along `line`, back from where they stand to the town, each with what they carry back. */
    turn(members: readonly number[], line: walkersOf.Line, carries: readonly walkersOf.Carry[]) {
      const length = lineLength(line);
      members.forEach((n, k) => {
        trips.set(n, { line: lineBetween(line, 0, length - k * FILE), carry: carries[k] ?? 'none', home: true, set: false });
        pending.add(n);
      });
    },
    /** Whether carriers all stand at the end of their way. */
    landed: (members: readonly number[]) => members.every((n) => trips.get(n)?.set === true && walkers.standing(n)),
    /** Takes carriers back into the town's work. */
    end(members: readonly number[]) {
      for (const n of members) {
        trips.delete(n);
        pending.add(n);
      }
    },
    /** Wears a way out to another town into the turf, as the volume holds its columns. */
    wear(line: readonly Point[]) {
      wearing.push([...line]);
    },
    /** What the town lacks, the most pressing first, and whether it has no source of its own for it. */
    short(): { kind: Stock; urgent: boolean }[] {
      if (!town || !stores) return [];
      const out: { kind: Stock; urgent: boolean }[] = [];
      const waiting = site && !site.foot ? lacking(site) : undefined;
      if (waiting) out.push({ kind: waiting, urgent: !sourceOf(waiting) });
      if (options.party && town.houses.length && stores.logs.count < WOODPILE && !out.some((one) => one.kind === 'logs')) out.push({ kind: 'logs', urgent: !woodComes() });
      if (stores.food.count < keepOf('food') / 2) out.push({ kind: 'food', urgent: false });
      return out;
    },
    /**
     * How many of a stock the town can send: past what its own building and people keep, or past a
     * little when the other has no source of it, or all it has set aside.
     */
    spare(kind: Stock, urgent: boolean) {
      if (!stores) return 0;
      const keep = held[kind] > 0 ? 0 : urgent && kind !== 'food' ? Math.min(keepOf(kind), 2) + 2 : keepOf(kind) + 2;
      return Math.max(0, stores[kind].count - keep);
    },
    /** Whether the town has a source of its own for a stock. */
    makes: (kind: Stock) => town !== undefined && sourceOf(kind),
    /** Sets `count` of a stock aside from the town's own building as it comes in, for another town; 0 lets it go. */
    hold(kind: Stock, count: number) {
      held[kind] = count;
    },
    /** Takes up to `most` of a stock out of the stores; says how many. */
    take(kind: Stock, most: number) {
      let taken = 0;
      while (taken < most && stores && take(stores[kind])) taken++;
      return taken;
    },
    /** Puts `count` of a stock into the stores. */
    give(kind: Stock, count: number) {
      for (let n = 0; n < count && stores; n++) give(stores[kind]);
    },
    /**
     * Sends the last `carries.length` people still in the town off along `line` to found a town,
     * each with what it carries, walking out from the hearth; they stand at its end. Says who went.
     */
    depart(line: walkersOf.Line, carries: readonly walkersOf.Carry[]) {
      const going: number[] = [];
      for (let n = walkers.figures.length - 1; n >= CAMP && going.length < carries.length; n--) if (!away.has(n) && !leaving.has(n)) going.push(n);
      const length = lineLength(line);
      going.forEach((n, k) => {
        // In file, the first carry leading: each a spacing behind the one before, at the start and at the end
        const from = (going.length - 1 - k) * FILE;
        leaving.set(n, { gather: pointAlong(line, from), line: lineBetween(line, from, length - k * FILE), carry: carries[k]!, going: false });
        pending.add(n);
      });
      return going;
    },
    /** Whether every one of `party` stands at the end of their way. */
    arrived: (party: readonly number[]) => party.every((n) => leaving.get(n)?.going === true && walkers.standing(n)),
    /** Takes `party` out of the town for good, as the town they found takes them in. */
    part(party: readonly number[]) {
      for (const n of party) {
        leaving.delete(n);
        parted.add(n);
        away.add(n);
        pending.add(n);
      }
      retask();
    },
    /** Begins a party's first house on a plot planned round its gable, through the town's own way of building; says whether it began. */
    raiseFirst(plot: Plot) {
      if (!town || site) return false;
      const first = siteOf(houseOf({ ...plot, courses: 0 }, groundAt, roofOf(plot)), false);
      site = first;
      begin(first);
      retask();
      return true;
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
          haulWay,
          pile: town.pile,
          spots: town.spots,
          houses: town.houses,
          roof: town.roof,
          stores: stores && Object.fromEntries(Object.entries(stores).map(([name, kept]) => [name, kept.count])),
          quarry: quarry && { middle: quarry.middle, stand: quarry.stand, left: quarry.cells.length, rim: quarry.rim.count },
          trees: { left: trees.filter((tree) => tree.standing).length, felled: felled.size, nearest: trees.find((tree) => tree.standing) },
          fields: fields.map((field) => ({ middle: field.middle, stage: field.stage, margin: field.margin, withered: field.withered })),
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
          unplaced: [...unplaced],
          ruins: ruins.map((ruin) => ({ middle: middleOf(ruin.plot), hours: Math.round(hours - ruin.at) })),
          away: away.size,
          flow: { ...flow },
          why: { ...why, wood: woodWhy() },
          roles: roster().reduce<Record<string, number>>((counts, role) => ((counts[role] = (counts[role] ?? 0) + 1), counts), {}),
          roster: roster(),
          opened: [...doors].filter(([house, angle]) => angle > 1 && town!.houses.includes(house)).map(([house]) => ({ door: house.door, middle: middleOf(house.plot), floor: house.floor })),
          cleared: { ...cleared },
          woodlot: woodlot && { at: [woodlot.x, woodlot.z], trips: woodlot.trips, track: woodlot.track },
          orchard: orchard.length,
          second: second && { at: [second.x, second.z], by: second.by, lane: second.lane, houses: clustered(second) },
          rebuilt: rebuilt.map((plot) => ({ middle: middleOf(plot), front: pointIn(plot, plot.door, -7), floor: town!.houses.find((house) => house.plot === plot)?.floor ?? 0 })),
          full,
          style: town.style,
          rows: props.rows,
          leaving: leaving.size,
          trips: trips.size,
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
