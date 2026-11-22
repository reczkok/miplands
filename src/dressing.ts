import { instances, meshPool } from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { type TgpuRoot } from 'typegpu';
import { mat3, quat } from 'wgpu-matrix';
import type { Blocks } from './blocks.ts';
import type { Edge } from './edges.ts';
import { WHEEL_OUT } from './buildings.ts';
import { Kind, SEA } from './cells.ts';
import { householdOf, NEAR_LEVEL, plotRandom, windowLight } from './households.ts';
import { cellOf, columnKey, dwelt, middleOf, STOREY, STYLES, type House, type Style } from './houses.ts';
import { COLORS } from './land.ts';
import { looks, nightLook } from './look.ts';

/**
 * The finer work on the town's houses and round them, at the scale of a hand rather than a cell, as
 * the looks ask: proud posts, beams, braces, quoins and log ends (`depth-a`); panes set into their
 * openings with sills, lintels, shutters and a door leaf (`depth-b`); boards along every gable with
 * either; fenced yards with beds, woodpiles, benches and washing, and a well with a trough at the
 * square (`yards`); and lanterns by some doors (`night-a`, `night-b`), with a small light pool each
 * under `night-b`. Each house's work follows from its plot and household, so it stands the same
 * through every rebuild. It draws at every distance, over the stand-ins past the volume's hand-over
 * as over the houses' cells nearer.
 */

type V3 = [number, number, number];
type Q = Float32Array;

const CAPACITY = 12288;
/** How far a timber or stone fitting stands proud of the wall, and a pane sits into its opening. */
const PROUD = 0.13;
const INSET = 0.32;
const UP: V3 = [0, 1, 0];
const colorOf = (kind: number): V3 => [COLORS[kind]!.x, COLORS[kind]!.y, COLORS[kind]!.z];
const scaled = (color: V3, by: number): V3 => [color[0] * by, color[1] * by, color[2] * by];
const TIMBER: V3 = [0.16, 0.1, 0.055];
const IRON: V3 = [0.05, 0.045, 0.04];
const GLASS: V3 = [0.025, 0.03, 0.035];
const BARK: V3 = [0.13, 0.085, 0.05];
const HEDGE: V3 = [0.035, 0.07, 0.02];
const LEAVES: V3 = [0.1, 0.2, 0.05];
const SOIL: V3 = [0.17, 0.11, 0.07];
const WATER: V3 = [0.02, 0.035, 0.04];
const CLOTHS: V3[] = [
  [0.62, 0.6, 0.55],
  [0.22, 0.28, 0.42],
  [0.5, 0.2, 0.14],
  [0.55, 0.5, 0.3],
];
/** A lantern's flame at full dark, and the pool it lays on the wall and ground under `night-b`. */
const LANTERN: V3 = [3.2, 1.5, 0.5];
const POOL = { color: [1, 0.6, 0.28] as V3, intensity: 2.2, range: 5.5 };
/** The hearth's own light under `night-b`, raised to the flames so it lights the faces and ground round it, a pool of five to eight cells. */
const HEARTH = { color: [1, 0.55, 0.22] as V3, intensity: 7, range: 4.5 };
/** A small pool on the threshold of the doors nearest the square, where the lanes meet it: two to four cells. */
const THRESHOLD = { color: [1, 0.6, 0.28] as V3, intensity: 1.6, range: 3 };
const THRESHOLDS = 2;
/**
 * A lantern's glow from afar: a cube that grows with distance, in cells across a cell away, so it
 * stays a point of a few pixels; shown past `GLOW_FROM` cells, where the lantern itself shrinks
 * under a pixel.
 */
const GLOW_GROWTH = 0.0022;
const GLOW_FROM = 40;
/** The most light pools `night-b` adds, beside the hearth's, so the lamps' table keeps room. */
const POOLS = 6;
/** A plain window's light at full dusk, which the households' light tints. */
const LIGHT: V3 = [0.75, 0.465, 0.25];
/** A forge's coals, lit by day as by night, and a shrine's candle. */
const FORGE: V3 = [2.6, 0.75, 0.18];
const CANDLE: V3 = [2.4, 1.3, 0.5];
const FORGE_POOL = { color: [1, 0.45, 0.15] as V3, intensity: 3, range: 6 };
const FISH: V3 = [0.42, 0.42, 0.4];
/** How fast a water wheel turns, in radians a second. */
const WHEEL_TURN = 0.6;
const SAILCLOTH: V3 = [0.62, 0.56, 0.46];
const BRUSH: V3 = [0.3, 0.27, 0.16];
/** Peeled poles bleached by the sun, as a ramada's are. */
const PEELED: V3 = [0.72, 0.66, 0.56];
const BRONZE: V3 = [0.32, 0.2, 0.08];
const CANOPIES: V3[] = [
  [0.5, 0.12, 0.08],
  [0.55, 0.45, 0.2],
  [0.15, 0.25, 0.35],
  [0.45, 0.42, 0.36],
];
const PRODUCE: V3[] = [
  [0.45, 0.06, 0.03],
  [0.5, 0.25, 0.03],
  [0.12, 0.3, 0.04],
  [0.5, 0.42, 0.1],
];
/** How far from the eye a building's fine work shows; past it the cells and stand-ins carry it. */
const FADE = 80;

/** The small work a house can show near its door, read at six to ten cells. */
type Detail = 'frame' | 'plinth' | 'shutters' | 'mullions' | 'herbs' | 'bench' | 'tails' | 'brackets' | 'boxes' | 'logs' | 'ladder' | 'horno' | 'rack';
/**
 * Each style's details, after its references: Bayleaf's oak mullions, framed door and herb garden
 * and Long Wittenham's rubble base on the meadow; Ieud's river-stone base, rafter tails and shutter
 * pairs in the woods; Maison Cornec's granite door surround and bench on the coast; Taos' ladders,
 * hornos and pole racks on dry ground; Ballenberg's eaves brackets, window band and log store high
 * up and in the snow. Every house frames its door and takes two or three of the rest, never the
 * same set as a house near it.
 */
const DETAILS: Record<Style, readonly Detail[]> = {
  meadow: ['plinth', 'mullions', 'herbs', 'bench'],
  woods: ['plinth', 'tails', 'shutters', 'logs'],
  coast: ['plinth', 'shutters', 'bench'],
  dry: ['ladder', 'horno', 'rack'],
  high: ['plinth', 'brackets', 'boxes', 'logs', 'shutters'],
  snow: ['plinth', 'brackets', 'logs', 'shutters'],
};
/** How near another house may stand and still not share a house's details. */
const NEIGHBOURS = 16;
const CLAY: V3 = [0.4, 0.17, 0.08];
const GRANITE: V3 = [0.4, 0.39, 0.37];
const HERBS: V3[] = [[0.2, 0.24, 0.09], [0.3, 0.25, 0.12], [0.16, 0.19, 0.07]];
const FLOWERS: V3[] = [[0.6, 0.04, 0.03], [0.68, 0.2, 0.3], [0.72, 0.68, 0.62]];
const CHILE: V3 = [0.48, 0.06, 0.03];

/** The table of point lights the pools go into, as the scene's lamps are. */
export interface Lamps<Id> {
  add(values: { position: V3; color: V3; intensity: number; range: number }): Id;
  write(id: Id, values: { intensity: number }): void;
  remove(id: Id): void;
}

/** The town as the dressing reads it. */
export interface Laid {
  hearth: readonly number[];
  houses: readonly House[];
  roof: number;
  site?: { house: House } | undefined;
}

/** Rotates a quaternion about the vertical by `yaw`, then about its own z by `tilt`. */
function turned(yaw: number, tilt = 0, out: Q = quat.create() as Q): Q {
  quat.fromAxisAngle(UP, yaw, out);
  if (tilt) quat.multiply(out, quat.fromAxisAngle([0, 0, 1], tilt), out);
  return out;
}

/** Rotates a quaternion about the vertical by `yaw`, then about its own x by `pitch`. */
function tipped(yaw: number, pitch: number): Q {
  const out = turned(yaw);
  return quat.multiply(out, quat.fromAxisAngle([1, 0, 0], pitch), out) as Q;
}

export function create<Id>(root: TgpuRoot, blocks: Blocks, lamps?: Lamps<Id>) {
  const cube = meshes.box();
  const pool = meshPool.create(root, meshPool.roomFor([cube]));
  const box = pool.add(cube);
  const set = instances.create(root, pool, { capacity: CAPACITY });
  /** The rows that glow after dark, and how lit they were last written. */
  let glowing: { id: instances.Id; light: V3 }[] = [];
  /** The lanterns' far glows, each with where it hangs and its size as last written. */
  let farGlows: { id: instances.Id; at: V3; size: number }[] = [];
  let pools: Id[] = [];
  /** How many of the last pools are thresholds. */
  let thresholds = 0;
  /** Where the forges glow, for `night-b`'s pools. */
  let forges: V3[] = [];
  /** Each building's rows with their sizes, hidden past `FADE` from the eye, and the group rows go into now. */
  let groups: { at: V3; rows: { id: instances.Id; scale: V3 }[]; hidden: boolean; fade?: number }[] = [];
  /**
   * The water wheels, each with its building's group, how its blocks turn about the axle (its house's
   * yaw, and which way the house's back lies from it) and where each block stands as the wheel has turned.
   */
  let wheels: { group: (typeof groups)[number]; yaw: number; handed: number; hub: V3; axle: V3; rows: { id: instances.Id; at: (turn: number) => V3 }[] }[] = [];
  let wheelTurn = 0;
  let group: { id: instances.Id; scale: V3 }[] | undefined;
  let shading = -1;
  /** The houses dressed so far with their details, so no two neighbours share a set. */
  let chosen: { at: [number, number]; key: string }[] = [];
  /** Each house's details past its door's frame, for shots. */
  const kits = new Map<House, readonly Detail[]>();
  /** A house's details: its door's frame and two or three of its style's, a set no house near it took. */
  function detailsOf(house: House, random: () => number) {
    const options = [...DETAILS[house.plot.style ?? 'meadow']];
    const [mx, mz] = middleOf(house.plot);
    const near = new Set(chosen.filter(({ at }) => Math.hypot(at[0] - mx, at[1] - mz) < NEIGHBOURS).map(({ key }) => key));
    let picked: Detail[] = [];
    for (let tries = 0; tries < 16 && (tries === 0 || near.has(picked.join())); tries++) {
      for (let n = options.length - 1; n > 0; n--) {
        const k = Math.floor(random() * (n + 1));
        [options[n], options[k]] = [options[k]!, options[n]!];
      }
      picked = options.slice(0, options.length > 2 && random() < 0.5 ? 3 : 2).sort();
    }
    chosen.push({ at: [mx, mz], key: picked.join() });
    kits.set(house, picked);
    return new Set<Detail>(['frame', ...picked]);
  }
  /** The houses and site last dressed. */
  let built: House[] = [];
  let siteWas: House | undefined;
  /** The water's edges laid at the town, dressed with its houses. */
  let edges: readonly Edge[] = [];
  let edgesWere: readonly Edge[] = [];
  /** The yards laid, each with its house, its middle and its depth. */
  let placed: { house: House; middle: V3; depth: number }[] = [];
  /** Where the lanterns hang, for `night-b`'s pools. */
  let lanterns: V3[] = [];
  /** The columns the yards' fences, the well and the trough take, which walkers keep out of. */
  const taken = new Set<number>();

  /** The heights each column's rows stand over, for shots that keep posts and racks out of their view. */
  const standing = new Map<number, number[]>();
  const stand = (x: number, z: number, y0: number, y1: number) => {
    const key = columnKey(Math.floor(x), Math.floor(z));
    const spans = standing.get(key);
    if (spans) spans.push(y0, y1);
    else standing.set(key, [y0, y1]);
  };
  const turn = mat3.create();
  /** Whether `beam` is adding a row, having stood it along its own length. */
  let stood = false;
  const add = (mesh: typeof box, position: V3, rotation: Q, scale: V3, color: V3, roughness = 0.85, emission?: V3) => {
    if (scale[1] > 0 && !stood) {
      // Every column its turned box covers, over the height it covers
      mat3.fromQuat(rotation, turn);
      const half = [0, 1, 2].map((i) => (Math.abs(turn[i]!) * scale[0] + Math.abs(turn[4 + i]!) * scale[1] + Math.abs(turn[8 + i]!) * scale[2]) / 2);
      for (let x = Math.floor(position[0] - half[0]!); x <= Math.floor(position[0] + half[0]!); x++) {
        for (let z = Math.floor(position[2] - half[2]!); z <= Math.floor(position[2] + half[2]!); z++) stand(x, z, position[1] - half[1]!, position[1] + half[1]!);
      }
    }
    const id = set.add(mesh, { position, rotation: [...rotation], scale, color, roughness, ...(emission ? { emission: [0, 0, 0] } : {}) });
    if (emission) glowing.push({ id, light: emission });
    group?.push({ id, scale: [...scale] as V3 });
    return id;
  };
  /** A row glowing by day as by night, as a forge's coals do. */
  const lit = (mesh: typeof box, position: V3, rotation: Q, scale: V3, color: V3, glow: V3) => {
    const id = set.add(mesh, { position, rotation: [...rotation], scale, color, roughness: 0.9, emission: glow });
    group?.push({ id, scale: [...scale] as V3 });
    return id;
  };

  const along = [0, 0, 0] as V3;
  const spin = quat.create() as Q;
  const middle = [0, 0, 0] as V3;
  /** A block from `a` to `b`: where it stands and how it turns, into `middle` and `spin`, and its length. */
  const pose = (a: V3, b: V3) => {
    for (let i = 0; i < 3; i++) {
      along[i] = b[i]! - a[i]!;
      middle[i] = (a[i]! + b[i]!) / 2;
    }
    const length = Math.hypot(...along);
    quat.rotationTo(UP, [along[0] / length, along[1] / length, along[2] / length], spin);
    return length;
  };
  /** A block from `a` to `b`, `w` across and `d` deep about its length, its depth facing `out`. */
  const beam = (a: V3, b: V3, w: number, d: number, color: V3, mesh = box, roughness = 0.85) => {
    const length = pose(a, b);
    for (let k = 0; k <= Math.ceil(length); k++) {
      const f = k / Math.ceil(length);
      const y = a[1] + along[1] * f;
      stand(a[0] + along[0] * f, a[2] + along[2] * f, y - w / 2, y + w / 2);
    }
    stood = true;
    const id = add(mesh, [...middle], spin, [w, length, d], color, roughness);
    stood = false;
    return id;
  };

  /**
   * The working things a building's use shows: a smithy's anvil, quench tub, coal heap and forge
   * glow; a sawpit's log over the pit and the piles either side; a boat shed's boat and fish racks;
   * a granary's staddle caps and step; the stalls' canopies and goods; the shrine's candle and
   * flowers; the well's hoist, roof, bucket and water.
   */
  function fit(house: House, at: (s: number, y: number, t: number) => V3, yaw: number, random: () => number) {
    const { plot, floor } = house;
    const [W, D] = [plot.width, plot.depth];
    const wood = scaled(TIMBER, 1.4);
    const along = (s: number, y: number, t0: number, t1: number, radius: number, color: V3) => beam(at(s, y, t0), at(s, y, t1), radius * 2, radius * 2, color, box, 0.9);
    switch (plot.use) {
      case 'smithy': {
        add(box, at(W / 2, floor + 0.3, 1.4), turned(0), [0.55, 0.6, 0.55], scaled(BARK, 1.3));
        add(box, at(W / 2, floor + 0.72, 1.4), turned(yaw), [0.8, 0.24, 0.32], IRON, 0.4);
        add(box, at(W / 2 + 0.5, floor + 0.76, 1.4), turned(yaw), [0.3, 0.14, 0.18], IRON, 0.4);
        add(box, at(W - 1.4, floor + 0.3, 1.2), turned(0), [0.7, 0.6, 0.7], scaled(TIMBER, 1.2));
        add(box, at(W - 1.4, floor + 0.58, 1.2), turned(0), [0.58, 0.04, 0.58], WATER, 0.1);
        // The forge's coals glowing on the hearth by day as by night, and the bellows beside it
        const coals = at(1.5, floor + 1.05, D - 2 + 0.5);
        lit(box, coals, turned(yaw), [1.6, 0.12, 0.7], [0.05, 0.03, 0.02], FORGE);
        forges.push([coals[0], coals[1] + 0.6, coals[2]]);
        add(box, at(3.1, floor + 0.9, D - 1.5), turned(yaw, 0.3), [0.5, 0.5, 0.9], [0.22, 0.13, 0.08]);
        // The coal heap outside the bay, and a stack of iron bars
        for (let k = 0; k < 6; k++) add(box, at(-0.9 + (k % 3) * 0.35, floor + 0.2 + Math.floor(k / 3) * 0.3, 1 + (k % 2) * 0.4), turned(yaw + k), [0.6 - Math.floor(k / 3) * 0.2, 0.4, 0.6], [0.03, 0.03, 0.035], 1);
        for (let k = 0; k < 4; k++) add(box, at(W + 0.6, floor + 0.06 + k * 0.08, 1.5), turned(yaw), [0.1, 0.06, 1.8], IRON, 0.5);
        break;
      }
      case 'sawpit': {
        const middle = Math.floor(W / 2) + 0.5;
        along(middle, floor + 0.4, 0.6, D - 0.6, 0.38, scaled(BARK, 1.1));
        add(box, at(middle, floor + 1.2, D / 2), turned(yaw), [0.05, 1.6, 0.9], IRON, 0.4);
        // Logs waiting on one side, sawn boards stacked on the other
        for (let row = 0; row < 3; row++) for (let n = 0; n < 3 - row; n++) along(-1.1 - n * 0.75 - row * 0.37, floor + 0.38 + row * 0.66, 0.8, D - 0.8, 0.36, n % 2 ? BARK : scaled(BARK, 1.25));
        for (let k = 0; k < 7; k++) add(box, at(W + 1.1, floor + 0.08 + k * 0.12, D / 2), turned(yaw, (random() - 0.5) * 0.02), [1.2, 0.1, D - 2], scaled(TIMBER, 1.9 + random() * 0.3), 0.9);
        if (plot.style && STYLES[plot.style].flat) {
          // A ramada as Taos builds them: sun-bleached peeled posts, each a little askew, two beams along
          // their tops, and thin poles across them far enough apart that the sky shows between, a few
          // armfuls of brush thrown over
          const peeled = () => scaled(PEELED, 0.9 + random() * 0.2);
          const shade = house.eave + 1;
          for (const [s, t] of [[0.5, 0.5], [W - 0.5, 0.5], [0.5, D - 0.5], [W - 0.5, D - 0.5], [0.5, Math.floor(D / 2) + 0.5], [W - 0.5, Math.floor(D / 2) + 0.5]] as const) {
            const lean = (random() - 0.5) * 0.12;
            beam(at(s, floor - 0.3, t), at(s + lean, shade - 0.1, t + lean), 0.24, 0.24, peeled(), box, 0.9);
          }
          for (const s of [0.5, W - 0.5]) beam(at(s, shade, -0.4), at(s, shade, D + 0.4), 0.22, 0.22, peeled(), box, 0.9);
          for (let t = 0.1; t < D; t += 0.8) beam(at(-0.3, shade + 0.18, t + (random() - 0.5) * 0.15), at(W + 0.3, shade + 0.18, t + (random() - 0.5) * 0.15), 0.1, 0.1, peeled(), box, 0.9);
          for (let k = 0; k < 3; k++) add(box, at(1 + random() * (W - 2), shade + 0.3, 1 + random() * (D - 2)), turned(yaw + random() * 3), [1.2, 0.08, 0.6], scaled(BRUSH, 0.8 + random() * 0.4), 0.95);
        }
        break;
      }
      case 'boatshed': {
        // The boat in the shed's open end on the water, and racks of fish drying in the air beside it
        const water = 40 + 0.15;
        add(box, at(W / 2, water + 0.3, D - 2.6), turned(yaw), [1.3, 0.5, 3.6], scaled(TIMBER, 1.1));
        add(box, at(W / 2, water + 0.45, D - 2.6 + 1.9), turned(yaw, 0), [0.7, 0.4, 0.6], scaled(TIMBER, 1.1));
        add(box, at(W / 2, water + 0.58, D - 2.6), turned(yaw), [1.0, 0.05, 3.1], scaled(TIMBER, 1.8));
        const rackAt = (s: number, t: number) => at(s, floor, t);
        for (const t of [0.5, 2.5, 4.5]) {
          for (const side of [-0.45, 0.45]) {
            const foot = rackAt(-2.4 + side, t);
            add(box, [foot[0], foot[1] + 1.1, foot[2]], turned(yaw, side * 0.5), [0.12, 2.3, 0.12], wood);
          }
        }
        for (const lift of [1.3, 2]) along(-2.4, floor + lift, 0.4, 4.6, 0.05, wood);
        // The fish, hung in pairs down both rails
        for (const lift of [1.3, 2]) {
          for (let k = 0; k < 9; k++) {
            const p = at(-2.4 + (k % 2 ? 0.1 : -0.1), floor + lift - 0.32, 0.7 + k * 0.45);
            add(box, p, turned(yaw), [0.08, 0.5, 0.16], scaled(FISH, 0.8 + random() * 0.4), 0.4);
          }
        }
        break;
      }
      case 'granary': {
        for (const [u, v] of [[0, 0], [W - 1, 0], [0, D - 1], [W - 1, D - 1], [Math.floor(W / 2), 0], [Math.floor(W / 2), D - 1], [0, Math.floor(D / 2)], [W - 1, Math.floor(D / 2)]] as const) {
          add(box, at(u + 0.5, floor - 1.88, v + 0.5), turned(0), [1.15, 0.24, 1.15], colorOf(Kind.stone), 0.9);
        }
        add(box, at(plot.door + 0.5, floor - 0.62, -0.55), turned(yaw), [0.9, 0.12, 0.6], wood);
        add(box, at(plot.door + 0.5, floor - 1.3, -1.05), turned(yaw), [0.9, 0.12, 0.6], wood);
        for (const side of [0.1, 0.9]) beam(at(plot.door + side, floor - 2, -1.4), at(plot.door + side, floor - 0.5, -0.3), 0.1, 0.1, wood);
        break;
      }
      case 'stalls': {
        // A canopy over each bay, sloping from its tall back posts to the front, in its own cloth
        for (let s = 0; s + 3 <= W; s += 3) {
          const cloth = CANOPIES[(s / 3 + Math.floor(random() * 4)) % CANOPIES.length]!;
          const fall = Math.atan2(1, D);
          add(box, at(s + 1.5, floor + 2.55, D / 2 - 0.1), turned(yaw + Math.PI / 2, fall), [D + 0.9, 0.06, 3.1], cloth, 0.95);
          for (let k = 0; k < 4; k++) add(box, at(s + 0.6 + k * 0.6, floor + 1.95, -0.5), turned(yaw), [0.6, 0.22, 0.03], k % 2 ? cloth : scaled(cloth, 0.55), 0.95);
          // Goods on the counter: crates, baskets and heaps of produce
          for (let k = 0; k < 4; k++) {
            const p = at(s + 0.75 + (k % 2) * 1.2, floor + 1.15, 0.35 + Math.floor(k / 2) * 0.1);
            const kind = Math.floor(random() * 3);
            if (kind === 0) add(box, p, turned(yaw + random() * 0.3), [0.45, 0.3, 0.4], scaled(TIMBER, 2), 0.9);
            else if (kind === 1) add(box, p, turned(0), [0.45, 0.28, 0.45], [0.42, 0.3, 0.14], 0.95);
            else for (let n = 0; n < 4; n++) add(box, [p[0] + (n % 2) * 0.16 - 0.08, p[1] - 0.05 + Math.floor(n / 2) * 0.1, p[2]], turned(yaw + n), [0.15, 0.15, 0.15], PRODUCE[Math.floor(random() * PRODUCE.length)]!, 0.7);
          }
        }
        break;
      }
      case 'shrine': {
        const niche = at(1.5, floor + 1.15, 0.8);
        add(box, niche, turned(0), [0.12, 0.3, 0.12], [0.6, 0.55, 0.45], 0.6);
        add(box, [niche[0], niche[1] + 0.22, niche[2]], turned(yaw), [0.05, 0.09, 0.05], [0.4, 0.3, 0.1], 0.5, CANDLE);
        for (let k = 0; k < 5; k++) add(box, at(0.6 + k * 0.45, floor + 0.08, -0.35 - (k % 2) * 0.2), turned(yaw + k), [0.14, 0.16, 0.14], PRODUCE[k % PRODUCE.length]!, 0.8);
        break;
      }
      case 'well': {
        add(box, at(1.5, floor - 2.4, 1.5), turned(0), [0.95, 0.04, 0.95], WATER, 0.1);
        for (const s of [0.3, 2.7]) add(box, at(s, floor + 1.2, 1.5), turned(yaw), [0.16, 2.4, 0.16], wood);
        beam(at(0.2, floor + 1.75, 1.5), at(2.8, floor + 1.75, 1.5), 0.18, 0.18, scaled(TIMBER, 1.2), box);
        const shingles = colorOf(house.roof === Kind.adobe ? Kind.plank : house.roof);
        for (const side of [-1, 1]) add(box, at(1.5, floor + 2.5, 1.5 + side * 0.45), turned(yaw + Math.PI / 2, side * 0.6), [1.2, 0.08, 2.9], shingles, 0.95);
        add(box, at(0.55, floor + 1.2, 0.55), turned(0), [0.36, 0.38, 0.36], scaled(TIMBER, 1.5));
        beam(at(1.5, floor + 1.75, 1.5), at(1.5, floor + 0.2, 1.5), 0.02, 0.02, [0.45, 0.42, 0.36]);
        add(box, at(W - 0.5, floor + 0.98, 1.5), turned(yaw), [0.6, 0.04, 2.4], WATER, 0.1);
        break;
      }
      case 'mill': {
        if (plot.mill === 'wind') {
          // Four sails on a shaft out of the cap's front, each a stock with a lattice of bars and a cloth,
          // at rest square to the walls so every part is a block on the house's grid
          const hub = at(W / 2, floor + 2 * STOREY + 2.6, 0.2);
          beam(at(W / 2, hub[1], 1.6), hub, 0.34, 0.34, BARK);
          add(box, hub, turned(yaw), [0.6, 0.6, 0.5], scaled(TIMBER, 0.8));
          for (let k = 0; k < 4; k++) {
            const angle = (k * Math.PI) / 2;
            const [c, s] = [Math.cos(angle), Math.sin(angle)];
            const tip = (r: number, side: number) => at(W / 2 + c * r - s * side, hub[1] + s * r + c * side, -0.05);
            beam(tip(0.2, 0), tip(5.2, 0), 0.16, 0.12, wood);
            for (let r = 1.4; r <= 5.2; r += 0.6) beam(tip(r, 0), tip(r, 0.85), 0.05, 0.05, wood);
            beam(tip(1.4, 0.85), tip(5.2, 0.85), 0.06, 0.06, wood);
            add(box, tip(3.3, 0.43), turned(yaw, angle), [3.7, 0.8, 0.02], SAILCLOTH, 0.95);
          }
        } else {
          // A wheel out behind the mill, its foot a cell deep in the water: its axle on a frame of posts out
          // of the water, a plank bridge and the shaft back to the mill, two rims with their spokes,
          // paddles between them, and the race over its top
          const r = 2.3;
          const y = SEA + 1.35;
          const tc = D + WHEEL_OUT + 0.4;
          const s0 = W - 0.5;
          const on = (a: number, out: number, radius = r) => at(s0 - 0.7 + out, y + Math.sin(a) * radius, tc + Math.cos(a) * radius);
          beam(at(s0 - 1, y, tc), at(s0 + 1, y, tc), 0.3, 0.3, BARK, box);
          for (const side of [-0.85, 0.85]) {
            beam(at(s0 + side, SEA - 1.2, tc), at(s0 + side, y + 0.2, tc), 0.24, 0.24, scaled(TIMBER, 0.7));
            beam(at(s0 + side, SEA - 1.2, tc - r - 0.4), at(s0 + side, floor - 0.1, tc - r - 0.4), 0.2, 0.2, scaled(TIMBER, 0.7));
          }
          add(box, at(s0 - 1.2, floor - 0.15, (D + tc - r - 0.2) / 2), turned(yaw), [0.9, 0.12, tc - r - 0.2 - D], wood);
          beam(at(s0 - 1.2, y, D), at(s0 - 1.2, y, tc), 0.22, 0.22, BARK, box);
          const dark = scaled(TIMBER, 0.7);
          // Blocks on a grid a fifth of the radius across, turning together as one: two stepped rims with a
          // cross of spokes, and paddles stepping out past them between the rims
          const [o0, o1] = [at(0, 0, 0), at(1, 0, 0)];
          const wheel: (typeof wheels)[number] = { group: groups.at(-1)!, yaw, hub: on(0, 0.7, 0), axle: [o1[0] - o0[0], 0, o1[2] - o0[2]], handed: Math.sign(Math.sin(yaw) * (at(0, 0, 1)[0] - at(0, 0, 0)[0]) + Math.cos(yaw) * (at(0, 0, 1)[2] - at(0, 0, 0)[2])), rows: [] };
          wheels.push(wheel);
          const q = r / 5;
          const block = (i: number, j: number, out: number, deep: number, color: V3) => {
            const where = (turn: number) => on(Math.atan2(j, i) - turn, out, Math.hypot(i, j) * q);
            wheel.rows.push({ id: add(box, where(0), turned(yaw), [deep, q, q], color), at: where });
          };
          for (let j = -6; j <= 6; j++) {
            for (let i = -6; i <= 6; i++) {
              const from = Math.hypot(i, j);
              const crossed = i === 0 || j === 0;
              if (Math.abs(from - 5) < 0.5 || (crossed && from > 0 && from < 4.5)) for (const out of [0.35, 1.05]) block(i, j, out, 0.16, dark);
              else if (from > 5.5 && from < 6.5 && (crossed || Math.abs(i) === Math.abs(j))) block(i, j, 0.7, 0.86, wood);
            }
          }
          add(box, on(Math.PI / 2, 0.7, r + 0.75), turned(yaw), [0.8, 0.12, 0.9], wood);
          add(box, on(Math.PI / 2, 0.7, r + 0.82), turned(yaw), [0.7, 0.04, 0.7], WATER, 0.1);
        }
        break;
      }
      case 'chapel': {
        // The bell, hung from a yoke in its opening high on the front wall, or in the tower's belfry
        const mid = Math.floor(W / 2) + 0.5;
        const [yoke, t] = plot.style && STYLES[plot.style].flat ? [house.eave + 3.8, 0.5] : [house.top - 5.2, 2.5];
        beam(at(mid - 0.5, yoke, t), at(mid + 0.5, yoke, t), 0.12, 0.12, scaled(TIMBER, 0.8));
        add(box, at(mid, yoke - 0.35, t), turned(0), [0.36, 0.32, 0.36], BRONZE, 0.35);
        add(box, at(mid, yoke - 0.7, t), turned(0), [0.56, 0.42, 0.56], BRONZE, 0.35);
        add(box, at(mid, yoke - 0.95, t), turned(0), [0.66, 0.1, 0.66], scaled(BRONZE, 0.85), 0.35);
        break;
      }
    }
  }

  /** One house's work, in its own frame: `s` across from its left wall, `t` back from its front, `y` up. */
  function dress(house: House) {
    const { plot, floor } = house;
    const [W, D] = [house.body.width, house.body.depth];
    const use = plot.use ?? 'cottage';
    const style = plot.style ? STYLES[plot.style] : undefined;
    const [ox, oz] = cellOf(plot, 0, 0);
    const [ax, az] = [cellOf(plot, 1, 0)[0] - ox, cellOf(plot, 1, 0)[1] - oz];
    const [bx, bz] = [cellOf(plot, 0, 1)[0] - ox, cellOf(plot, 0, 1)[1] - oz];
    const yaw = Math.atan2(-az, ax);
    const at = (s: number, y: number, t: number): V3 => [ox + 0.5 + ax * (s - 0.5) + bx * (t - 0.5), y, oz + 0.5 + az * (s - 0.5) + bz * (t - 0.5)];
    const eave = house.eave;
    const random = plotRandom(plot, 0xd7e5);
    fit(house, at, yaw, random);
    const household = householdOf(house);
    const openings = new Set<string>();
    for (const window of house.windows) openings.add(`${window.cell[0]},${window.cell[1]},${window.cell[2]}`);
    const [dx, dz] = cellOf(plot, plot.door, 0);
    openings.add(`${dx},${floor},${dz}`).add(`${dx},${floor + 1},${dz}`);
    const open = (u: number, y: number, v: number) => {
      const [x, z] = cellOf(plot, u, v);
      return openings.has(`${x},${y},${z}`);
    };

    /**
     * The four walls: where each starts, which way it runs and faces, its length, and the turn that
     * lays a box's x along it and its z out of it.
     */
    const walls = [
      { name: 'front', s0: 0, t0: 0, run: [1, 0], out: [0, -1], length: W, yaw },
      { name: 'back', s0: 0, t0: D, run: [1, 0], out: [0, 1], length: W, yaw },
      { name: 'left', s0: 0, t0: 0, run: [0, 1], out: [-1, 0], length: D, yaw: yaw - Math.PI / 2 },
      { name: 'right', s0: W, t0: 0, run: [0, 1], out: [1, 0], length: D, yaw: yaw - Math.PI / 2 },
    ] as const;
    type Wall = (typeof walls)[number];
    /** The local cell of a wall's `a`th cell along it. */
    const cellAlong = (wall: Wall, a: number): [number, number] =>
      wall.name === 'front' ? [a, 0] : wall.name === 'back' ? [a, D - 1] : wall.name === 'left' ? [0, a] : [W - 1, a];
    /** A point on a wall `a` along it, `o` out from its face. */
    const onWall = (wall: Wall, a: number, y: number, o: number) => at(wall.s0 + wall.run[0] * a + wall.out[0] * o, y, wall.t0 + wall.run[1] * a + wall.out[1] * o);
    /** A box on a wall, `size` along it, up and out, its middle `a` along and `o` out, tilted by `tilt`. */
    const onto = (wall: Wall, a: number, y: number, o: number, size: V3, color: V3, roughness = 0.85, tilt = 0, mesh = box, emission?: V3) =>
      add(mesh, onWall(wall, a, y, o), turned(wall.yaw, tilt), size, color, roughness, emission);
    const styleOf = (storey: number) => (plot.walls === 'mixed' ? (storey === 0 ? 'stone' : 'timber') : plot.walls);
    const stoneColor = colorOf(Kind.stone);
    const timber = scaled(TIMBER, 0.9 + random() * 0.25);
    const kit = dwelt(use) && looks('depth-b') ? detailsOf(house, random) : new Set<Detail>();

    if (looks('depth-a') && dwelt(use)) {
      for (let storey = 0; storey < plot.storeys; storey++) {
        const base = floor + storey * STOREY;
        const style = styleOf(storey);
        for (const wall of walls) {
          const L = wall.length;
          if (style === 'timber') {
            // Posts at the corners and every third cell, broken where an opening cuts them
            const posts = [0];
            for (let a = 3; a < L - 1; a += 3) posts.push(a);
            posts.push(L - 1);
            for (const a of posts) {
              const [u, v] = cellAlong(wall, a);
              let from = base;
              for (let y = base; y <= base + STOREY - 1; y++) {
                const cut = open(u, y, v) || y === base + STOREY - 1;
                if (cut) {
                  if (y > from) onto(wall, a + 0.5, (from + y) / 2, PROUD / 2, [0.78, y - from, PROUD], timber);
                  from = y + 1;
                }
              }
            }
            // The plate under the eaves or the next floor, and the sill beam along the floor
            onto(wall, L / 2, base + STOREY - 0.5, PROUD / 2, [L + 0.02, 0.7, PROUD + 0.01], timber);
            if (storey === 0) {
              const door = wall.name === 'front' ? plot.door : -9;
              const runs = door < 0 ? [[0, L]] : [[0, door], [door + 1, L]];
              for (const [a0, a1] of runs) if (a1! > a0!) onto(wall, (a0! + a1!) / 2, base + 0.18, PROUD / 2, [a1! - a0!, 0.36, PROUD + 0.01], timber);
            }
            // A brace in each corner panel the openings leave whole, rising towards the corner post
            for (const [a0, a1] of [[1, 3], [L - 3, L - 1]] as const) {
              if (a1 - a0 < 2 || a0 < 1 || a1 > L - 1) continue;
              let clear = true;
              for (let a = a0; a < a1; a++) for (let y = base; y < base + STOREY - 1; y++) if (open(...cellAlong(wall, a), y)) clear = false;
              if (!clear) continue;
              const rising = a0 === 1 ? -1 : 1;
              const tilt = rising * Math.atan2(a1 - a0, STOREY - 1);
              onto(wall, (a0 + a1) / 2, base + (STOREY - 1) / 2, PROUD / 2, [0.42, Math.hypot(a1 - a0, STOREY - 1) - 0.1, PROUD * 0.8], timber, 0.85, tilt);
            }
          }
          if (style === 'stone') {
            // Quoins at both ends, long and short by turns, and a lintel over each opening
            for (let y = base; y < base + STOREY; y++) {
              const long = (y + (wall.name === 'front' || wall.name === 'back' ? 0 : 1)) % 2 === 0;
              const size = long ? 0.95 : 0.55;
              onto(wall, size / 2 - 0.05, y + 0.5, PROUD / 2 - 0.03, [size, 0.9, PROUD], stoneColor, 0.9);
              onto(wall, L - size / 2 + 0.05, y + 0.5, PROUD / 2 - 0.03, [size, 0.9, PROUD], stoneColor, 0.9);
            }
          }
          if (style === 'cabin') {
            // Log ends crossing at the corners, a course each way by turns
            const ends = wall.name === 'front' || wall.name === 'back';
            for (let y = base; y < base + STOREY; y++) {
              if ((y % 2 === 0) !== ends) continue;
              for (const a of [-0.3, L + 0.3]) onto(wall, a, y + 0.5, -0.5, [0.5, 0.34, 0.5], scaled(BARK, 1.6), 0.9, Math.PI / 2, box);
            }
          }
        }
      }
    }

    if (looks('depth-b') && dwelt(use)) {
      const shutterColor: V3 = random() < 0.5 ? [0.07, 0.11, 0.07] : [0.12, 0.055, 0.035];
      for (const window of house.windows) {
        const [u, v] = [window.cell[0], window.cell[2]];
        const [lu, lv] = (() => {
          const [x0, z0] = cellOf(plot, 0, 0);
          return [(u - x0) * ax + (v - z0) * az, (u - x0) * bx + (v - z0) * bz];
        })();
        const wall = lv === 0 ? walls[0] : lv === D - 1 ? walls[1] : lu === 0 ? walls[2] : walls[3];
        const a = (wall.name === 'front' || wall.name === 'back' ? lu : lv) + 0.5;
        const y = window.cell[1];
        const stone = styleOf(Math.floor((y - floor) / STOREY)) === 'stone' || y >= eave;
        const light = windowLight(house, window, LIGHT, NEAR_LEVEL);
        // The pane set into the opening, its glazing bars or Bayleaf's three oak mullions, a sill out
        // front and a lintel over it
        onto(wall, a, y + 0.5, -INSET - 0.04, [1, 1, 0.08], GLASS, 0.2, 0, box, light);
        if (kit.has('mullions')) for (const k of [-0.3, 0, 0.3]) onto(wall, a + k, y + 0.5, -INSET + 0.04, [0.11, 0.96, 0.1], scaled(TIMBER, 1.3));
        else {
          onto(wall, a, y + 0.5, -INSET + 0.02, [0.07, 0.96, 0.04], timber);
          onto(wall, a, y + 0.55, -INSET + 0.02, [0.96, 0.07, 0.04], timber);
        }
        onto(wall, a, y - 0.05, 0.1 - INSET / 2, [1.2, 0.12, INSET + 0.2], stone ? stoneColor : timber, 0.9);
        onto(wall, a, y + 1.08, PROUD / 2, [1.3, 0.16, PROUD], stone ? stoneColor : timber, 0.9);
        if (kit.has('shutters') && y < eave) {
          // Boarded leaves with a ledge across each, open flat beside the window or closed over it
          const shut = random() < 0.35;
          for (const side of [-1, 1]) {
            const [k, o] = shut ? [side * 0.25, -0.05] : [side * 0.78, 0.05];
            onto(wall, a + k, y + 0.5, o, [shut ? 0.48 : 0.5, 0.95, 0.07], shutterColor);
            for (const lift of [0.2, 0.8]) onto(wall, a + k, y + lift, o + 0.05, [0.44, 0.1, 0.04], scaled(shutterColor, 0.7));
          }
        }
        if (kit.has('boxes') && y < eave && wall.name !== 'back') {
          // A window box on brackets under the sill, red and pink geraniums in it
          onto(wall, a, y + 0.06, 0.32, [1.1, 0.26, 0.3], timber);
          onto(wall, a, y + 0.22, 0.32, [1, 0.1, 0.26], LEAVES, 0.9);
          for (let n = 0; n < 4; n++) onto(wall, a - 0.36 + n * 0.24, y + 0.3, 0.3 + (n % 2) * 0.05, [0.2, 0.16, 0.2], FLOWERS[(n + Math.floor(random() * 2)) % FLOWERS.length]!, 0.8);
        }
      }
      // The door's leaf set back in its opening, and its lintel
      const front = walls[0];
      onto(front, plot.door + 0.5, floor + 1, -0.28, [1, 2, 0.1], scaled(TIMBER, 1.6));
      for (const k of [0.25, 0.75]) onto(front, plot.door + k, floor + 1, -0.22, [0.04, 1.9, 0.02], scaled(TIMBER, 0.8));
    }

    const flat = style?.flat === true;
    if (flat && dwelt(use) && (looks('depth-a') || looks('depth-b'))) {
      // The vigas' round ends through the side walls under the top roof, every other cell
      const y = house.eave - 0.45;
      for (let t = (plot.storeys === 2 ? 2 : 0) + 1.5; t < plot.depth - 1; t += 2) {
        for (const [s0, s1] of [[0.2, -0.5], [house.body.width - 0.2, house.body.width + 0.5]] as const) beam(at(s0, y, t), at(s1, y, t), 0.22, 0.22, scaled(TIMBER, 1.5), box);
      }
    }
    if ((looks('depth-a') || looks('depth-b')) && !flat && use !== 'stalls' && use !== 'well' && plot.mill !== 'wind') {
      // Barge boards up both gables along the roof's outer steps, at its pitch, meeting at the ridge
      const pitch = plot.pitch ?? style?.pitch ?? 1;
      const over = use === 'shrine' ? 0 : use === 'sawpit' ? Math.min(style?.eave ?? 1, 1) : (style?.eave ?? 1);
      const ends = Math.min(over, 1);
      const jetty = use === 'hall' && plot.walls === 'timber' && plot.storeys === 2 ? 1 : 0;
      const base = (use === 'sawpit' ? eave + 1 : eave) + 1;
      const color = scaled(TIMBER, 1.2);
      // Along the plot's width, or with a ridge across the front along its depth
      const across = plot.across === true;
      const [span0, span1] = across ? [-jetty, D] : [0, W];
      const run = (span1 - span0) / 2 + over;
      const rise = run * pitch;
      const length = Math.hypot(run, rise);
      const tilt = Math.atan2(run, rise);
      const ridgeAt = across ? [-0.06 - ends, W + ends + 0.06] : [-jetty - ends - 0.06, D + ends + 0.06];
      for (const end of ridgeAt) {
        for (const side of [-1, 1]) {
          const middle = side < 0 ? span0 - over + run / 2 : span1 + over - run / 2;
          const p = across ? at(end, base + rise / 2, middle) : at(middle, base + rise / 2, end);
          add(box, p, turned(across ? yaw - Math.PI / 2 : yaw, side * tilt), [0.5, length, 0.1], color);
        }
      }
    }

    /**
     * A house's details near its door and along its eaves, from its style's `DETAILS`, and for every
     * house the ridge capped and the chimney's cap and pots, which carry it from further off.
     */
    function details() {
      const pitch = plot.pitch ?? style?.pitch ?? 1;
      const over = style?.eave ?? 1;
      const ends = Math.min(over, 1);
      const across = plot.across === true;
      const jetty = plot.use === 'hall' && plot.walls === 'timber' && plot.storeys === 2 ? 1 : 0;
      const eaves = across ? [walls[0], walls[1]] : [walls[2], walls[3]];
      const gables = across ? [walls[2], walls[3]] : [walls[0], walls[1]];
      const [bx, bz] = cellOf(plot, plot.door, D);
      const doorWall = Math.floor(house.door[0]) === bx && Math.floor(house.door[2]) === bz ? walls[1] : walls[0];
      const groundAt = (p: V3) => {
        const [x, z] = [Math.floor(p[0]), Math.floor(p[2])];
        return blocks.holds(x, z) ? blocks.ground(x, z) : house.door[1];
      };
      const dark = scaled(TIMBER, 0.85);
      const pale = scaled(PEELED, 0.85);
      /** The underside of the roof over the `s`th cell along a gable `L` long. */
      const underRoof = (s: number, L: number) => {
        const u = Math.floor(s);
        const e = Math.min(u + over, L - 1 + over - u);
        const heightAt = (e: number) => eave + Math.floor(e * pitch + 1e-6);
        return Math.max(eave, Math.min(heightAt(e - 1) + 1, heightAt(e)));
      };

      if (kit.has('frame')) {
        // The door's frame and lintel, granite on stone walls as at Maison Cornec, a peeled pole over a
        // Taos doorway, and a threshold stone on its step
        const d0 = plot.door;
        if (flat) beam(onWall(doorWall, d0 - 0.45, floor + 2.12, 0.08), onWall(doorWall, d0 + 1.45, floor + 2.12, 0.08), 0.24, 0.24, pale, box, 0.9);
        else {
          const color = styleOf(0) === 'stone' ? GRANITE : scaled(TIMBER, 0.7);
          for (const k of [-0.1, 1.1]) onto(doorWall, d0 + k, floor + 1.02, 0.06, [0.2, 2.04, 0.12], color, 0.9);
          onto(doorWall, d0 + 0.5, floor + 2.14, 0.08, [1.5, 0.26, 0.16], color, 0.9);
        }
        const step = Math.min(floor, groundAt(onWall(doorWall, d0 + 0.5, 0, 0.5)));
        if (step >= floor - 1) onto(doorWall, d0 + 0.5, step + 0.03, 0.36, [1.3, 0.12, 0.7], scaled(stoneColor, 0.85), 0.9);
      }
      if (kit.has('plinth')) {
        // A dark course along the foot of the walls: Long Wittenham's rubble, Ieud's river stones one by one
        for (const wall of walls) {
          const L = wall.length;
          const runs = wall === doorWall ? [[-0.2, plot.door - 0.05], [plot.door + 1.05, L + 0.2]] : [[-0.2, L + 0.2]];
          for (const [a0, a1] of runs as [number, number][]) {
            if (plot.style !== 'woods') {
              if (a1 > a0) onto(wall, (a0 + a1) / 2, floor - 0.2, 0.08, [a1 - a0, 0.84, 0.16], scaled(stoneColor, 0.45), 0.95);
              continue;
            }
            for (const [y, h] of [[floor - 0.6, 0.44], [floor - 0.12, 0.44]] as const) {
              for (let a = a0 + (y > floor - 0.3 ? 0.2 : 0); a < a1 - 0.25; ) {
                const w = Math.min(0.5 + random() * 0.45, a1 - a);
                onto(wall, a + w / 2, y + (random() - 0.5) * 0.06, 0.1, [w - 0.06, h - 0.04 + random() * 0.08, 0.2], scaled(stoneColor, 0.3 + random() * 0.3), 0.95);
                a += w;
              }
            }
          }
        }
      }
      if (kit.has('bench')) {
        // A bench beside the door: a granite slab on two blocks on the coast, a plank on legs elsewhere
        const c = doorWall.length - plot.door - 1 >= 2.4 ? plot.door + 2.3 : plot.door - 1.3;
        if (c > 0.8 && c < doorWall.length - 0.8) {
          const g = groundAt(onWall(doorWall, c, 0, 0.4));
          const stone = plot.style === 'coast';
          const color = stone ? GRANITE : scaled(TIMBER, 1.5);
          onto(doorWall, c, g + 0.42, 0.36, [1.6, 0.1, 0.44], color, 0.9);
          for (const k of [-0.6, 0.6]) onto(doorWall, c + k, g + 0.19, 0.36, [stone ? 0.3 : 0.12, 0.38, 0.36], color, 0.9);
        }
      }
      if (kit.has('herbs')) {
        // Bunches of herbs from the garden drying on a peg rail beside the door
        const c = plot.door >= 1 ? plot.door - 0.5 : plot.door + 1.5;
        onto(doorWall, c, floor + 2.02, 0.1, [0.74, 0.05, 0.05], scaled(TIMBER, 0.8));
        for (let n = 0; n < 3; n++) onto(doorWall, c - 0.24 + n * 0.24, floor + 1.76, 0.12, [0.15, 0.44, 0.12], HERBS[n]!, 0.95, (random() - 0.5) * 0.2);
      }
      if (!flat && over > 0 && (kit.has('tails') || kit.has('brackets'))) {
        // Rafter tails out under the eaves; on high ground a strut under every other one, and the
        // purlins' ends out under each verge on struts of their own, as on Ballenberg's farmhouse
        const struts = kit.has('brackets');
        for (const wall of eaves) {
          for (let a = 0.5 - ends; a < wall.length + ends; a += struts ? 2 : 1) {
            onto(wall, a, eave - 0.12, (over + 0.15) / 2, [0.17, 0.22, over + 0.15], dark);
            if (struts && a > 0 && a < wall.length) beam(onWall(wall, a, eave - 1.3, 0.05), onWall(wall, a, eave - 0.2, over - 0.3), 0.15, 0.15, dark);
          }
        }
        if (struts) {
          for (const wall of gables) {
            const L = wall.length;
            for (const s of [0.5, L / 2, L - 0.5]) {
              const y = underRoof(s, L);
              onto(wall, s, y - 0.16, (ends + 0.3) / 2, [0.22, 0.3, ends + 0.3], dark);
              beam(onWall(wall, s, y - 1.3, 0.05), onWall(wall, s, y - 0.3, ends), 0.14, 0.14, dark);
            }
          }
        }
      }
      if (kit.has('logs')) {
        // A log store against a wall with no low window, the cut ends stacked out, under a lean-to roof on two posts
        for (const wall of [...gables, ...eaves]) {
          if (wall === doorWall) continue;
          let c = -1;
          for (let a = 1; a + 3 <= wall.length - 1 && c < 0; a++) {
            let clear = true;
            for (let k = a; k < a + 3; k++) for (const y of [floor, floor + 1]) if (open(...cellAlong(wall, k), y)) clear = false;
            if (clear) c = a + 1.5;
          }
          if (c < 0) continue;
          const g = groundAt(onWall(wall, c, 0, 0.8));
          const out = tipped(wall.yaw, Math.PI / 2);
          for (let row = 0; row < 4; row++) {
            for (let n = 0; n < 7; n++) {
              const d = 0.28 + random() * 0.06;
              add(box, onWall(wall, c - 1.04 + n * 0.32 + (row % 2) * 0.16, g + 0.16 + row * 0.29, 0.42), out, [d, 0.72, d], scaled(PEELED, 0.6 + random() * 0.3), 0.9);
            }
          }
          for (const k of [-1.25, 1.25]) onto(wall, c + k, g + 0.9, 0.95, [0.14, 1.8, 0.14], scaled(TIMBER, 1.1));
          add(box, onWall(wall, c, g + 1.85, 0.55), tipped(wall.yaw, 0.3), [2.8, 0.08, 1.35], scaled(TIMBER, 1.3), 0.9);
          break;
        }
      }
      if (kit.has('ladder')) {
        // A Taos ladder up the front to the roof, its poles standing on past the top
        const a = plot.door < W / 2 ? W - 1.2 : 1.2;
        const g = house.door[1];
        const top = (plot.storeys === 2 ? floor + STOREY + 1 : eave + 1) + 1.1;
        for (const k of [-0.28, 0.28]) beam(onWall(walls[0], a + k, g, 1.1), onWall(walls[0], a + k, top, 0.1), 0.1, 0.1, pale, box, 0.9);
        for (let y = g + 0.4; y < top - 1.1; y += 0.4) {
          const o = 1.1 - ((y - g) / (top - g)) * 1;
          beam(onWall(walls[0], a - 0.3, y, o), onWall(walls[0], a + 0.3, y, o), 0.06, 0.06, pale, box, 0.9);
        }
      }
      const [hornoSide, rackSide] = plot.door < W / 2 ? [walls[3], walls[2]] : [walls[2], walls[3]];
      if (kit.has('horno')) {
        // A beehive oven of earth beside the house, its mouth facing away
        const a = Math.min(2, D - 1.5);
        const p = onWall(hornoSide, a, 0, 1.6);
        const g = groundAt(p);
        const clay = scaled(colorOf(Kind.adobe), 0.92);
        for (const [r, h, y] of [[1.5, 0.45, 0.22], [1.36, 0.4, 0.62], [1.08, 0.34, 0.97], [0.68, 0.26, 1.25]] as const) add(box, [p[0], g + y, p[2]], turned(0), [r, h, r], clay, 0.95);
        onto(hornoSide, a, g + 0.55, 2.28, [0.42, 0.42, 0.06], [0.03, 0.025, 0.02], 0.95);
      }
      if (kit.has('rack')) {
        // A rack of peeled poles beside the house, chile and corn hung along its lower rail
        const c = Math.min(2.5, D - 1.5);
        const g = groundAt(onWall(rackSide, c, 0, 1.4));
        for (const k of [-1.2, 1.2]) beam(onWall(rackSide, c + k, g - 0.2, 1.4), onWall(rackSide, c + k, g + 2.3, 1.4), 0.14, 0.14, pale, box, 0.9);
        for (const y of [1.5, 2.15]) beam(onWall(rackSide, c - 1.5, g + y, 1.4), onWall(rackSide, c + 1.5, g + y, 1.4), 0.09, 0.09, pale, box, 0.9);
        for (let n = 0; n < 7; n++) onto(rackSide, c - 0.9 + n * 0.3, g + 1.2, 1.4, [0.13, 0.55, 0.13], n % 3 === 2 ? [0.55, 0.42, 0.12] : scaled(CHILE, 0.8 + random() * 0.4), 0.7);
      }

      if (!flat && !style?.snow) {
        // The ridge capped along its length: a rolled ridge with crossed spars on thatch, boards meeting
        // over it with a finial at each end on shingles as at Ieud, a row of ridge tiles on slate and tile
        const [a0, a1, b0, b1] = across ? [-jetty, D - 1, 0, W - 1] : [0, W - 1, -jetty, D - 1];
        const top = eave + Math.floor(Math.floor((a1 - a0 + 2 * over) / 2) * pitch + 1e-6) + 1;
        const mid = (a0 + a1 + 1) / 2;
        const [l0, l1] = [b0 - ends, b1 + 1 + ends];
        const length = l1 - l0;
        const point = (a: number, y: number, b: number) => (across ? at(b, y, a) : at(a, y, b));
        const lengthwise = across ? yaw - Math.PI / 2 : yaw;
        const m = (l0 + l1) / 2;
        if (house.roof === Kind.thatch) {
          add(box, point(mid, top + 0.12, m), turned(lengthwise), [1.7, 0.34, length + 0.1], scaled(colorOf(Kind.thatch), 0.8), 0.95);
          for (const side of [-0.62, 0.62]) add(box, point(mid + side, top + 0.3, m), turned(lengthwise), [0.06, 0.06, length], scaled(TIMBER, 1.6), 0.9);
          for (let b = l0 + 0.3, k = 0; b < l1 - 0.2; b += 0.55, k++) add(box, point(mid, top + 0.3, b), turned(lengthwise + (k % 2 ? 0.4 : -0.4)), [1.3, 0.05, 0.06], scaled(TIMBER, 1.6), 0.9);
        } else if (house.roof === Kind.shingle) {
          const slope = Math.atan(pitch);
          for (const side of [-1, 1]) add(box, point(mid + side * 0.27 * Math.cos(slope), top + 0.22 - 0.27 * Math.sin(slope), m), turned(lengthwise, -side * slope), [0.6, 0.07, length + 0.4], scaled(TIMBER, 1.1), 0.9);
          for (const b of [l0 - 0.15, l1 + 0.15]) add(box, point(mid, top + 0.6, b), turned(0), [0.13, 1, 0.13], scaled(TIMBER, 1.1), 0.9);
        } else add(box, point(mid, top + 0.02, m), tipped(lengthwise, Math.PI / 2), [0.62, length + 0.1, 0.62], scaled(colorOf(house.roof), 0.65), 0.6);
      }
      if (house.smoke) {
        // The chimney's head: a capstone and a pot or two, or on dry ground two clay pots stacked
        const [cx, sy, cz] = house.smoke;
        const head = sy - 0.2;
        if (flat) {
          add(box, [cx, head + 0.16, cz], turned(0), [0.46, 0.32, 0.46], scaled(CLAY, 1.3), 0.85);
          add(box, [cx, head + 0.44, cz], turned(0), [0.36, 0.26, 0.36], scaled(CLAY, 1.15), 0.85);
        } else {
          add(box, [cx, head + 0.07, cz], turned(yaw), [1.22, 0.14, 1.22], scaled(stoneColor, 0.8), 0.9);
          const [rx, rz] = [cellOf(plot, 1, 0)[0] - cellOf(plot, 0, 0)[0], cellOf(plot, 1, 0)[1] - cellOf(plot, 0, 0)[1]];
          const pots = random() < 0.5 ? [0] : [-0.24, 0.24];
          for (const k of pots) add(box, [cx + rx * k, head + 0.42, cz + rz * k], turned(0), [0.3, 0.56, 0.3], CLAY, 0.8);
        }
      }
    }
    if (kit.size) details();

    if (nightLook() && household.lantern && dwelt(use)) {
      // A lantern on a bracket out from the front corner on the door's side, so it shows down the
      // path and along the side as well as to the square
      const side = plot.door < W / 2 ? 0 : W;
      const out = side === 0 ? -1 : 1;
      const y = floor + 1.85;
      const corner = at(side, y + 0.35, 0);
      const hung = at(side + out * 0.45, y, -0.45);
      beam(corner, [hung[0], y + 0.35, hung[2]], 0.06, 0.06, IRON);
      const facing = yaw + out * Math.PI / 4;
      add(box, hung, turned(facing), [0.26, 0.34, 0.26], IRON, 0.5);
      add(box, hung, turned(facing), [0.28, 0.24, 0.17], [0.4, 0.3, 0.15], 0.4, LANTERN);
      lanterns.push([hung[0], hung[1], hung[2]]);
      const grouped = group;
      group = undefined;
      farGlows.push({ id: add(box, hung, turned(0), [0, 0, 0], [0.02, 0.02, 0.02], 0.5, scaled(LANTERN, 0.6)), at: hung, size: 0 });
      group = grouped;
    }
  }

  /** The yards behind or beside the houses, fenced or hedged, each with its household's things. */
  function yards(laid: Laid) {
    const houses = laid.houses;
    const near = new Set<number>();
    for (const house of houses) for (let v = -2; v < house.plot.depth + 2; v++) for (let u = -2; u < house.plot.width + 2; u++) near.add(columnKey(...cellOf(house.plot, u, v)));
    const groundAt = (x: number, z: number) => (blocks.holds(x, z) ? blocks.ground(x, z) : undefined);
    /** Whether a column is free for a yard: dry ground that is no path, square or house's surround. */
    const free = (x: number, z: number, floor: number) => {
      const ground = groundAt(x, z);
      if (ground === undefined || Math.abs(ground - floor) > 1 || taken.has(columnKey(x, z))) return false;
      const under = blocks.get(x, ground - 1, z);
      if (under === Kind.path || under === Kind.cobble || under === Kind.sand) return false;
      if (blocks.get(x, ground, z) !== Kind.air) return false;
      for (let dz = -1; dz <= 1; dz++) for (let dx = -1; dx <= 1; dx++) if (blocks.get(x + dx, (groundAt(x + dx, z + dz) ?? ground) - 1, z + dz) === Kind.path) return false;
      return Math.hypot(x + 0.5 - laid.hearth[0]!, z + 0.5 - laid.hearth[2]!) > 7;
    };
    for (const house of houses) {
      if (house === laid.site?.house || !dwelt(house.plot.use ?? 'cottage')) continue;
      group = groupOf.get(house);
      const { plot, floor } = house;
      const [W, D] = [plot.width, plot.depth];
      const random = plotRandom(plot, 0x7a2d);
      // Behind the house, three cells deep, as far across as stays free
      const own = (u: number, v: number) => {
        const [x, z] = cellOf(plot, u, v);
        return !near.has(columnKey(x, z)) || (u >= -2 && v >= -2 && u < W + 2 && v < D + 2);
      };
      let depth = 0;
      for (let v = D + 1; v <= D + 4; v++) {
        let row = true;
        for (let u = 0; u < W; u++) {
          const [x, z] = cellOf(plot, u, v);
          if (!free(x, z, floor) || !own(u, v) || housesAt(houses, house, x, z)) row = false;
        }
        if (!row) break;
        depth = v - D;
      }
      if (depth < 2) continue;
      const [ox, oz] = cellOf(plot, 0, 0);
      const [ax, az] = [cellOf(plot, 1, 0)[0] - ox, cellOf(plot, 1, 0)[1] - oz];
      const [bx, bz] = [cellOf(plot, 0, 1)[0] - ox, cellOf(plot, 0, 1)[1] - oz];
      const yaw = Math.atan2(-az, ax);
      const at = (s: number, t: number, lift: number): V3 => {
        const p: V3 = [ox + 0.5 + ax * (s - 0.5) + bx * (t - 0.5), 0, oz + 0.5 + az * (s - 0.5) + bz * (t - 0.5)];
        // A yard's ground lies within a cell of the floor; a column under the house reads its roof
        p[1] = Math.min(floor + 1, Math.max(floor - 1, groundAt(Math.floor(p[0]), Math.floor(p[2])) ?? floor)) + lift;
        return p;
      };
      for (let v = D; v < D + 1 + depth; v++) for (let u = -1; u <= W; u++) taken.add(columnKey(...cellOf(plot, u, v)));
      placed.push({ house, middle: (() => { const [x, z] = cellOf(plot, Math.floor(W / 2), D + Math.ceil(depth / 2)); return [x + 0.5, floor, z + 0.5] as V3; })(), depth });
      const [s0, s1, t0, t1] = [-0.1, W + 0.1, D + 0.05, D + 1 + depth - 0.1];
      const hedged = random() < 0.3;
      const gate = random() < 0.5 ? 'left' : 'right';
      /** A run of fence or hedge from one corner to another, leaving a gate where it says. */
      const run = (a: [number, number], b: [number, number], gated: boolean) => {
        const length = Math.hypot(b[0] - a[0], b[1] - a[1]);
        const count = Math.max(1, Math.round(length / 1.4));
        const gap = gated ? Math.floor(count / 2) : -1;
        for (let k = 0; k < count; k++) {
          if (k === gap) continue;
          const p = (n: number) => [a[0] + ((b[0] - a[0]) * n) / count, a[1] + ((b[1] - a[1]) * n) / count] as [number, number];
          const [c0, c1] = [p(k), p(k + 1)];
          if (hedged) {
            // A hedge in leafy lumps, overlapping, each its own height, width and green, stepping along the run
            const flat = Math.abs(c1[1] - c0[1]) < 0.01;
            for (let k = 0; k < 3; k++) {
              const f = (k + 0.5) / 3 + (random() - 0.5) * 0.12;
              const mid = at(c0[0] + (c1[0] - c0[0]) * f, c0[1] + (c1[1] - c0[1]) * f, 0);
              const tall = 0.75 + random() * 0.55;
              const wide = 0.7 + random() * 0.35;
              const along = length / count / 2.2 + random() * 0.15;
              add(box, [mid[0], mid[1] + tall / 2, mid[2]], turned(yaw + (random() - 0.5) * 0.3), flat ? [along, tall, wide] : [wide, tall, along], scaled(random() < 0.5 ? HEDGE : LEAVES, 0.6 + 0.5 * random()), 0.95);
              if (random() < 0.6) add(box, [mid[0], mid[1] + tall + 0.12, mid[2]], turned(yaw + random()), [wide * 0.55, 0.3, wide * 0.55], scaled(LEAVES, 0.55 + 0.4 * random()), 0.95);
            }
          } else {
            for (const c of [c0, c1]) {
              const foot = at(c[0], c[1], 0);
              add(box, [foot[0], foot[1] + 0.5, foot[2]], turned(yaw, (random() - 0.5) * 0.08), [0.13, 1, 0.13], scaled(TIMBER, 1.5));
            }
            for (const lift of [0.4, 0.78]) beam(at(c0[0], c0[1], lift), at(c1[0], c1[1], lift), 0.06, 0.09, scaled(TIMBER, 1.7));
          }
        }
      };
      run([s0, t0], [s0, t1], gate === 'left');
      run([s0, t1], [s1, t1], false);
      run([s1, t1], [s1, t0], gate === 'right');
      // The household's things: a bed of greens, logs stacked on the back wall, washing on a line
      const things = ['bed', 'logs', 'washing'].filter(() => random() < 0.75);
      if (!things.length) things.push('bed');
      if (things.includes('logs')) {
        // A stack against the back wall, its logs end-on to the yard
        const length = Math.min(3, W - 1.5);
        for (let row = 0; row < 3; row++) {
          const count = Math.max(2, Math.round(length / 0.4)) - row;
          for (let n = 0; n < count; n++) {
            const s = 0.75 + (n + row * 0.5) * 0.4;
            beam(at(s, D + 0.05, 0.21 + row * 0.36), at(s, D + 0.95, 0.21 + row * 0.36), 0.4, 0.4, n % 2 ? BARK : scaled(BARK, 1.25), box, 0.9);
          }
        }
      }
      const yardDeep = depth;
      if (things.includes('bed')) {
        const [b0, b1] = [Math.max(0.6, W / 2 - 1.6), Math.min(W - 0.6, W / 2 + 1.6)];
        const t = D + 1 + yardDeep / 2 + 0.2;
        const mid = at((b0 + b1) / 2, t, 0.05);
        add(box, mid, turned(yaw), [b1 - b0, 0.12, 1.4], SOIL, 1);
        for (let s = b0 + 0.3; s < b1 - 0.1; s += 0.55) for (const dt of [-0.35, 0.35]) {
          const p = at(s, t + dt, 0.2);
          add(box, p, turned(yaw + random()), [0.32, 0.22 + random() * 0.12, 0.32], scaled(LEAVES, 0.8 + random() * 0.4), 0.9);
        }
      }
      if (things.includes('washing')) {
        const t = D + 1 + Math.min(yardDeep - 1, 1.2);
        const [p0, p1] = [at(0.3, t, 0), at(W - 0.3, t, 0)];
        for (const p of [p0, p1]) add(box, [p[0], p[1] + 0.85, p[2]], turned(yaw), [0.1, 1.7, 0.1], scaled(TIMBER, 1.5));
        beam([p0[0], p0[1] + 1.62, p0[2]], [p1[0], p1[1] + 1.62, p1[2]], 0.025, 0.025, [0.5, 0.48, 0.42]);
        const count = 2 + Math.floor(random() * 3);
        for (let n = 0; n < count; n++) {
          const k = (n + 1) / (count + 1);
          const p: V3 = [p0[0] + (p1[0] - p0[0]) * k, p0[1] + (p1[1] - p0[1]) * k + 1.3, p0[2] + (p1[2] - p0[2]) * k];
          add(box, p, turned(yaw), [0.45 + random() * 0.3, 0.6, 0.03], CLOTHS[Math.floor(random() * CLOTHS.length)]!, 0.95);
        }
      }
    }
  }
  /** Whether a column lies under a house other than `self`, or its surround. */
  function housesAt(houses: readonly House[], self: House, x: number, z: number) {
    for (const house of houses) if (house !== self && house.columns.has(columnKey(x, z))) return true;
    return false;
  }

  /**
   * The well by the square: a stone ring and its dark water, two posts and a little roof over a
   * windlass, a bucket on the rim, and a trough beside it, on the square's edge clear of the paths.
   */
  function well(laid: Laid) {
    const [hx, hy, hz] = laid.hearth as V3;
    let best: { x: number; z: number; score: number } | undefined;
    for (let n = 0; n < 24; n++) {
      const angle = (n / 24) * Math.PI * 2;
      const [x, z] = [hx + Math.cos(angle) * 5.2, hz + Math.sin(angle) * 5.2];
      const [cx, cz] = [Math.floor(x), Math.floor(z)];
      let score = 0;
      for (let dz = -2; dz <= 2; dz++) {
        for (let dx = -2; dx <= 2; dx++) {
          const ground = blocks.holds(cx + dx, cz + dz) ? blocks.ground(cx + dx, cz + dz) : undefined;
          if (ground === undefined) return;
          const under = blocks.get(cx + dx, ground - 1, cz + dz);
          if (under === Kind.path) score -= 3;
          if (blocks.get(cx + dx, ground, cz + dz) !== Kind.air || Math.abs(ground - hy) > 1) score -= 10;
          if (under === Kind.cobble) score += 1;
        }
      }
      for (const house of laid.houses) for (let dz = -2; dz <= 2; dz++) for (let dx = -2; dx <= 2; dx++) if (house.columns.has(columnKey(cx + dx, cz + dz))) score -= 20;
      if (!best || score > best.score) best = { x: cx + 0.5, z: cz + 0.5, score };
    }
    if (!best || best.score < -5) return;
    const { x, z } = best;
    const ground = blocks.ground(Math.floor(x), Math.floor(z));
    // Faced square to the grid, towards the hearth's side: a kerb of stone blocks round a square of water
    const yaw = Math.round(Math.atan2(hz - z, hx - x) / (Math.PI / 2)) * (Math.PI / 2);
    const stone = colorOf(Kind.stone);
    for (let n = 0; n < 4; n++) {
      const [along, side] = n < 2 ? [2.06, n * 2 - 1] : [1.22, n * 2 - 5];
      const size: V3 = n < 2 ? [0.42, 0.84, along] : [along, 0.84, 0.42];
      add(box, [x + (n < 2 ? side * 0.82 : 0), ground + 0.42, z + (n < 2 ? 0 : side * 0.82)], turned(0), size, scaled(stone, 0.88 + n * 0.04), 0.95);
    }
    add(box, [x, ground + 0.62, z], turned(0), [1.22, 0.04, 1.22], WATER, 0.1);
    const across: V3 = [Math.cos(yaw + Math.PI / 2), 0, Math.sin(yaw + Math.PI / 2)];
    for (const side of [-1, 1]) add(box, [x + across[0] * 1.1 * side, ground + 1.2, z + across[2] * 1.1 * side], turned(-yaw), [0.16, 2.4, 0.16], scaled(TIMBER, 1.4));
    beam([x - across[0] * 1.15, ground + 1.75, z - across[2] * 1.15], [x + across[0] * 1.15, ground + 1.75, z + across[2] * 1.15], 0.18, 0.18, scaled(TIMBER, 1.2), box);
    for (const side of [-1, 1]) {
      const tilt = side * 0.75;
      add(box, [x + Math.cos(yaw) * side * 0.5, ground + 2.65, z + Math.sin(yaw) * side * 0.5], turned(Math.PI / 2 - yaw, tilt), [1.35, 0.08, 2.7], colorOf(laid.roof), 0.95);
    }
    add(box, [x + across[0] * 0.55, ground + 1.0, z + across[2] * 0.55], turned(0), [0.36, 0.38, 0.36], scaled(TIMBER, 1.5));
    beam([x, ground + 1.75, z], [x, ground + 1.1, z], 0.02, 0.02, [0.45, 0.42, 0.36]);
    // The trough, along the well's side away from the hearth
    const out: V3 = [Math.cos(yaw), 0, Math.sin(yaw)];
    const tx = x - out[0] * 1.9;
    const tz = z - out[2] * 1.9;
    add(box, [tx, ground + 0.3, tz], turned(Math.PI / 2 - yaw), [1.9, 0.6, 0.7], scaled(TIMBER, 1.6), 0.9);
    add(box, [tx, ground + 0.58, tz], turned(Math.PI / 2 - yaw), [1.7, 0.04, 0.5], WATER, 0.1);
    for (let dz = -1; dz <= 1; dz++) for (let dx = -1; dx <= 1; dx++) taken.add(columnKey(Math.floor(x) + dx, Math.floor(z) + dz));
    taken.add(columnKey(Math.floor(tx), Math.floor(tz)));
  }

  /** Each building's group of rows, by building. */
  const groupOf = new Map<House, { id: instances.Id; scale: V3 }[]>();

  function rebuild(laid: Laid) {
    set.clear();
    glowing = [];
    farGlows = [];
    lanterns = [];
    forges = [];
    groups = [];
    wheels = [];
    groupOf.clear();
    placed = [];
    chosen = [];
    kits.clear();
    taken.clear();
    standing.clear();
    for (const id of pools) lamps?.remove(id);
    pools = [];
    shading = -1;
    for (const house of laid.houses) {
      if (house === laid.site?.house) continue;
      group = [];
      groupOf.set(house, group);
      const [mx, mz] = middleOf(house.plot);
      groups.push({ at: [mx, house.floor, mz], rows: group, hidden: false });
      dress(house);
    }
    for (const edge of edges) {
      group = [];
      groups.push({ at: edge.at, rows: group, hidden: false, fade: edge.shows });
      for (const row of edge.rows) add(box, row.at, turned(row.yaw, row.tilt), row.size, row.color, row.roughness);
    }
    group = undefined;
    if (looks('yards')) {
      if (!laid.houses.some((house) => house.plot.use === 'well')) well(laid);
      yards(laid);
      group = undefined;
    }
    if (looks('night-b') && lamps) {
      const [hx, hy, hz] = laid.hearth as V3;
      pools.push(lamps.add({ position: [hx, hy + 1.1, hz], ...HEARTH }));
      for (const at of forges.slice(0, 2)) pools.push(lamps.add({ position: at, ...FORGE_POOL }));
      const near = laid.houses.filter((house) => dwelt(house.plot.use ?? 'cottage')).sort((a, b) => Math.hypot(a.door[0] - hx, a.door[2] - hz) - Math.hypot(b.door[0] - hx, b.door[2] - hz));
      const doorsAt = near.slice(0, THRESHOLDS).map((house): V3 => [house.door[0], house.floor + 2.2, house.door[2]]);
      for (const at of lanterns.slice(0, POOLS - Math.min(2, forges.length) - doorsAt.length)) pools.push(lamps.add({ position: at, ...POOL }));
      for (const at of doorsAt) pools.push(lamps.add({ position: at, ...THRESHOLD }));
      thresholds = doorsAt.length;
    }
  }

  return {
    renderer: set.renderer(),

    /** The yards laid, for shots. */
    get yards() {
      return placed;
    },
    /** A house's details past its door's frame, for shots. */
    kit: (house: House) => kits.get(house),
    /** Each water wheel's hub and the way its axle runs out from the mill's side, for shots. */
    wheels: () => wheels.map(({ hub, axle }) => ({ hub, axle })),
    /** Dresses the water's edges, from `edges.plan`, at the next update; their cells the caller stamps. */
    setEdges(laid: readonly Edge[]) {
      edges = laid;
    },
    /** How many rows it holds, for shots. */
    get rows() {
      return set.count;
    },
    /** Whether walkers keep out of a column: a yard's fence, the well or its trough. */
    blocks: (x: number, z: number) => taken.has(columnKey(x, z)),
    /** Whether a row stands in a cell: a post, a rack, a sail, for shots to keep out of their view. */
    stands(x: number, y: number, z: number) {
      const spans = standing.get(columnKey(Math.floor(x), Math.floor(z)));
      if (!spans) return false;
      for (let n = 0; n < spans.length; n += 2) if (spans[n]! < y + 1 && spans[n + 1]! > y) return true;
      return false;
    },

    /** Dresses the town again when its houses change, lights the panes and lanterns as `dusk` says, and sizes the lanterns' far glows for the eye. */
    update(laid: Laid | undefined, dusk: number, eye: readonly number[], dt = 0) {
      if (!laid) return;
      const site = laid.site?.house;
      if (edges !== edgesWere || site !== siteWas || laid.houses.length !== built.length || laid.houses.some((house, n) => built[n] !== house)) {
        built = [...laid.houses];
        siteWas = site;
        edgesWere = edges;
        rebuild(laid);
      }
      // Fine work shows near; past `FADE` the cells and stand-ins carry the building
      for (const g of groups) {
        const hidden = Math.hypot(g.at[0] - eye[0]!, g.at[1] - eye[1]!, g.at[2] - eye[2]!) > (g.fade ?? FADE);
        if (hidden === g.hidden) continue;
        g.hidden = hidden;
        for (const row of g.rows) set.fields.scale.set(row.id, ...(hidden ? ([0, 0, 0] as V3) : row.scale));
      }
      // The wheels turn while their mills are near enough to show them
      wheelTurn = (wheelTurn + dt * WHEEL_TURN) % (Math.PI * 2);
      for (const wheel of dt > 0 ? wheels : []) {
        if (wheel.group.hidden) continue;
        const rotation = tipped(wheel.yaw, wheel.handed * wheelTurn);
        for (const row of wheel.rows) {
          set.fields.position.write(row.id, row.at(wheelTurn));
          set.fields.rotation.write(row.id, rotation);
        }
      }
      for (const glow of farGlows) {
        const far = Math.hypot(glow.at[0] - eye[0]!, glow.at[1] - eye[1]!, glow.at[2] - eye[2]!);
        const wanted = dusk > 0 && far > GLOW_FROM ? Math.max(0.3, Math.round(far * GLOW_GROWTH * 8) / 8) : 0;
        if (wanted === glow.size) continue;
        glow.size = wanted;
        set.fields.scale.set(glow.id, wanted, wanted, wanted);
      }
      const now = Math.round(dusk * 32) / 32;
      if (now !== shading) {
        shading = now;
        for (const row of glowing) set.fields.emission.set(row.id, row.light[0] * now, row.light[1] * now, row.light[2] * now);
        if (lamps && pools.length) {
          lamps.write(pools[0]!, { intensity: HEARTH.intensity * now });
          const forged = Math.min(2, forges.length);
          for (const id of pools.slice(1, 1 + forged)) lamps.write(id, { intensity: FORGE_POOL.intensity * Math.max(now, 0.35) });
          const lit = pools.slice(1 + forged);
          lit.forEach((id, k) => lamps.write(id, { intensity: (k >= lit.length - thresholds ? THRESHOLD : POOL).intensity * now }));
        }
      }
      set.flush();
    },

    destroy() {
      for (const id of pools) lamps?.remove(id);
      set.destroy();
      pool.destroy();
    },
  };
}
