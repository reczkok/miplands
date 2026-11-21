import type { TgpuRoot } from 'typegpu';
import { Mode, type Blocks, type Shape } from './blocks.ts';
import { Kind, SEA } from './cells.ts';
import type { Effects } from './effects.ts';
import { boxShape, cellOf, columnKey, floorOf, houseOf, mark, middleOf, type House, type Plot, type Walls } from './houses.ts';
import { SEED } from './land.ts';
import * as peopleOf from './people.ts';
import * as propsOf from './props.ts';
import type { Terrain } from './terrain.ts';
import * as walkersOf from './walkers.ts';
import { wayBetween } from './ways.ts';

/**
 * A grey-box toy behind `?light&town`: a hamlet near the first monument, on a shore or a shelf, with
 * a hearth at its middle and a fixed footprint round it. Its houses are block edits from the
 * grammar in `houses.ts`; worn paths join their doors, the hearth, a woodpile and the shore; each
 * lived-in house sends up a thread of smoke, and one house stands half built in its scaffold.
 * Small people walk between them, each carrying something.
 */

type V3 = [number, number, number];

/** The town's reach from its hearth: its footprint, and the band its houses stand in. */
const FOOTPRINT = 48;
const RING = [9, 36] as const;
/** Finished houses, and the one being built. */
const HOUSES = 12;
/** How far from the first monument the hearth may lie, and the grid the search steps over. */
const AWAY = [50, 200] as const;
const SEARCH = 6;
/** The most a plot's ground may rise across it, in cells, and the gap kept between plots. */
const RISE = 3;
const GAP = 3;
/** The hearth's square, and the water a shore town wants within reach. */
const SQUARE = 4;
const SHORE = [24, 80] as const;
/** People in the town, and how often a chimney puffs, in seconds. */
const PEOPLE = 16;
const PUFF = 0.22;
/** The steady drift of smoke, in cells a second. */
const DRIFT = [0.6, 0.2] as const;

export interface Needs {
  blocks: Blocks;
  terrain: Pick<Terrain, 'landAt' | 'treeAt' | 'surfaceAt'>;
  effects: Effects;
  /** The first monument's column, once it stands. */
  monument: () => { x: number; z: number } | undefined;
  /** Puts a kind into a cell as the game does, so a lamp lights. */
  put: (x: number, y: number, z: number, kind: number) => void;
  /** How brightly the windows are lit, from 0 by day to 1 after dusk. */
  dusk: () => number;
}

export interface Options {
  /** Which people walk the town: Kenney's blocky characters or round procedural figures. */
  people: 'a' | 'b';
  /** Kenney's characters, split into their parts, for people `a`. */
  characters?: peopleOf.Characters;
}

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
  const people = peopleOf.create(root, PEOPLE, options.people, options.characters);
  const walkers = walkersOf.create(PEOPLE, random);
  const props = propsOf.create(root);
  /** The ground at a column: the volume's where it holds it, else the finest map's. */
  const groundAt = (x: number, z: number) => (blocks.holds(x, z) ? blocks.ground(x, z) : (terrain.landAt(x, z) ?? 0));
  /** Where someone stands in a column near the height `from`: the floor nearest it with two cells of air over it, under any eaves. */
  const standOn = (x: number, z: number, from: number) => {
    if (!blocks.holds(x, z)) return terrain.landAt(x, z) ?? from;
    const solid = (y: number) => blocks.get(x, y, z) !== Kind.air;
    let best = blocks.ground(x, z);
    for (let y = Math.round(from) + 6; y > from - 8; y--) if (solid(y - 1) && !solid(y) && !solid(y + 1) && Math.abs(y - from) < Math.abs(best - from)) best = y;
    return best;
  };

  let town: ReturnType<typeof plan> | undefined;
  let puffIn = 0;
  let time = 0;

  /** The best hearth near the first monument: dry, gentle ground with few trees, near the shore. */
  function site(mx: number, mz: number) {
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
    for (let dz = -RING[1]; dz <= RING[1]; dz += 3) {
      for (let dx = -RING[1]; dx <= RING[1]; dx += 3) {
        const out = Math.hypot(dx, dz);
        if (out > RING[1]) continue;
        const h = terrain.landAt(x + dx, z + dz);
        if (h === undefined) return undefined;
        if (h <= SEA && out < RING[1] - 8) return undefined;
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

  /** The nearest water a walk from a hearth, along sixteen bearings. */
  function shoreFrom(x: number, z: number) {
    let best: { x: number; z: number; away: number } | undefined;
    for (let n = 0; n < 16; n++) {
      const [ux, uz] = [Math.cos((n / 16) * Math.PI * 2), Math.sin((n / 16) * Math.PI * 2)];
      for (let out = SHORE[0]; out <= SHORE[1] && (!best || out < best.away); out += 2) {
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

  /** A plot of a size and walls whose middle lies near a point, its front towards the hearth. */
  function plotAt(cx: number, cz: number, hx: number, hz: number): Plot {
    const width = 5 + Math.floor(random() * 5);
    const depth = 5 + Math.floor(random() * 5);
    const [tx, tz] = [hx - cx, hz - cz];
    let facing = (Math.abs(tx) > Math.abs(tz) ? (tx > 0 ? 1 : 3) : tz > 0 ? 2 : 0) as Plot['facing'];
    // Now and then a house turns its gable to the slope rather than the hearth
    if (random() < 0.2) facing = ((facing + (random() < 0.5 ? 1 : 3)) % 4) as Plot['facing'];
    const storeys = random() < 0.3 ? 2 : 1;
    const walls = pick<Walls>(['timber', 'timber', 'stone', 'mixed', 'cabin']);
    const plot: Plot = { x: 0, z: 0, width, depth, facing, storeys, walls: storeys === 1 && walls === 'mixed' ? 'stone' : walls, door: 1 + Math.floor(random() * (width - 2)), chimney: 1 + Math.floor(random() * (width - 2)) };
    const [mx, mz] = middleOf(plot);
    plot.x = Math.round(cx - mx);
    plot.z = Math.round(cz - mz);
    return plot;
  }

  /** Whether a plot stands on dry ground gentle enough to step, clear of trees, the hearth and other plots. */
  function fits(plot: Plot, taken: Set<number>, hx: number, hz: number) {
    let [low, high] = [Infinity, -Infinity];
    for (let v = -GAP; v < plot.depth + GAP; v++) {
      for (let u = -GAP; u < plot.width + GAP; u++) {
        const [x, z] = cellOf(plot, u, v);
        if (taken.has(columnKey(x, z))) return false;
        if (Math.hypot(x + 0.5 - hx, z + 0.5 - hz) < SQUARE + 3) return false;
        const inside = u >= 0 && v >= 0 && u < plot.width && v < plot.depth;
        const h = terrain.landAt(x, z);
        if (h === undefined || h <= SEA + 1) return false;
        if ((inside || (u >= -1 && v >= -1 && u <= plot.width && v <= plot.depth)) && terrain.treeAt(x, z)) return false;
        if (inside) [low, high] = [Math.min(low, h), Math.max(high, h)];
      }
    }
    return high - low <= RISE;
  }

  /** Lays the town out round a hearth: its plots, the house being built, the woodpile and the paths. */
  function plan(hx: number, hz: number) {
    const taken = new Set<number>();
    const plots: Plot[] = [];
    for (let tries = 0; tries < 3000 && plots.length < HOUSES + 1; tries++) {
      const angle = random() * Math.PI * 2;
      const out = RING[0] + Math.sqrt(random()) * (RING[1] - RING[0]);
      const plot = plotAt(hx + Math.cos(angle) * out, hz + Math.sin(angle) * out, hx, hz);
      if (!fits(plot, taken, hx, hz)) continue;
      plots.push(plot);
      for (let v = 0; v < plot.depth; v++) for (let u = 0; u < plot.width; u++) taken.add(columnKey(...cellOf(plot, u, v)));
    }
    // The house nearest the hearth but one is the one being built, its walls two and a half courses up
    const order = plots.map((plot) => Math.hypot(middleOf(plot)[0] - hx, middleOf(plot)[1] - hz));
    const building = plots[order.indexOf([...order].sort((a, b) => a - b)[Math.min(1, order.length - 1)]!)]!;
    building.courses = 2.5;
    building.storeys = 1;
    const roof = roofAt(hx, hz);
    const houses = plots.map((plot) => houseOf(plot, groundAt, roof));
    const shore = shoreFrom(hx, hz);
    const hearth: V3 = [hx + 0.5, groundAt(hx, hz), hz + 0.5];
    const away = shore ? [hx - shore.x, hz - shore.z] : [1, 0];
    const length = Math.hypot(away[0]!, away[1]!) || 1;
    const pile: V3 = [Math.round(hx + (away[0]! / length) * (SQUARE + 2.5)), 0, Math.round(hz + (away[1]! / length) * (SQUARE + 2.5))];
    pile[1] = groundAt(pile[0], pile[2]);
    return { hearth, houses, building: houses[plots.indexOf(building)]!, shore, pile, roof };
  }

  /** The roof the land round a hearth gives: slate among firs and snow, tiles on red rock, thatch elsewhere. */
  function roofAt(x: number, z: number) {
    const kind = terrain.surfaceAt(x, z)?.kind;
    if (kind === Kind.clay || kind === Kind.sand) return Kind.tile;
    if (kind === Kind.snow || kind === Kind.stone) return Kind.slate;
    return Kind.thatch;
  }

  /** The ways people walk: each door to the hearth, the hearth to the shore, the woodpile to the house being built. */
  function routesOf(t: NonNullable<typeof town>) {
    const [hx, hz] = [Math.floor(t.hearth[0]), Math.floor(t.hearth[2])];
    // Houses and a cell round them, the scaffold's two, the woodpile and the water stand in the way
    const blocked = new Set<number>();
    for (const house of t.houses) {
      const margin = house === t.building ? 2 : 1;
      for (let v = -margin; v < house.plot.depth + margin; v++) for (let u = -margin; u < house.plot.width + margin; u++) blocked.add(columnKey(...cellOf(house.plot, u, v)));
    }
    for (let dz = -1; dz <= 1; dz++) for (let dx = -1; dx <= 1; dx++) blocked.add(columnKey(t.pile[0] + dx, t.pile[2] + dz));
    const heightAt = (x: number, z: number) => terrain.landAt(x, z) ?? 0;
    const wet = (x: number, z: number) => heightAt(x, z) <= SEA;
    const stops = (x: number, z: number) => blocked.has(columnKey(x, z)) || wet(x, z);
    const atHearth = (x: number, z: number) => Math.hypot(x - hx, z - hz) <= SQUARE - 0.5;
    const walk = (from: [number, number], arrived: (x: number, z: number) => boolean, goal: [number, number]) =>
      wayBetween(from, arrived, goal, [hx, hz], FOOTPRINT + 40, heightAt, stops) ?? [];
    const doors = t.houses.map((house) => walk([Math.floor(house.door[0]), Math.floor(house.door[2])], atHearth, [hx, hz]));
    const shore = t.shore ? walk([hx, hz], (x, z) => !wet(x, z) && [[1, 0], [-1, 0], [0, 1], [0, -1]].some(([dx, dz]) => wet(x + dx!, z + dz!)), [t.shore.x, t.shore.z]) : [];
    const site = t.building;
    const [sx, sz] = cellOf(site.plot, Math.floor(site.plot.width / 2), -3);
    const [px, pz] = [t.pile[0] + Math.sign(hx - t.pile[0]) * 2, t.pile[2] + Math.sign(hz - t.pile[2]) * 2];
    const work = walk([px, pz], (x, z) => x === sx && z === sz, [sx, sz]);
    return { doors, shore, work };
  }

  /** The paths worn into the turf along the routes, wider near the hearth, and the hearth's square. */
  function groundworks(t: NonNullable<typeof town>, routes: ReturnType<typeof routesOf>): Shape[] {
    const houseColumns = new Set<number>();
    for (const house of t.houses) for (const key of house.columns) houseColumns.add(key);
    const worn = new Map<number, [number, number]>();
    const wear = (x: number, z: number) => {
      if (!houseColumns.has(columnKey(x, z))) worn.set(columnKey(x, z), [x, z]);
    };
    const lines = [...routes.doors, routes.shore, routes.work];
    for (const line of lines) {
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
    const [hx, hz] = [Math.floor(t.hearth[0]), Math.floor(t.hearth[2])];
    const square = new Map<number, [number, number]>();
    for (let dz = -SQUARE; dz <= SQUARE; dz++) {
      for (let dx = -SQUARE; dx <= SQUARE; dx++) if (Math.hypot(dx, dz) <= SQUARE + 0.3) square.set(columnKey(hx + dx, hz + dz), [hx + dx, hz + dz]);
    }
    const shapes: Shape[] = [];
    for (const [cells, kind] of [[worn, Kind.path], [square, Kind.cobble]] as const) {
      const all = [...cells.values()].map(([x, z]) => [x, groundAt(x, z) - 1, z] as V3);
      if (!all.length) continue;
      const min: V3 = [Math.min(...all.map((c) => c[0])), Math.min(...all.map((c) => c[1])), Math.min(...all.map((c) => c[2]))];
      const size: V3 = [Math.max(...all.map((c) => c[0])) - min[0] + 1, Math.max(...all.map((c) => c[1])) - min[1] + 1, Math.max(...all.map((c) => c[2])) - min[2] + 1];
      const shape = boxShape(min, size, kind, Mode.coat);
      for (const cell of all) mark(shape, ...cell);
      shapes.push(shape);
    }
    // The fire's ring of stones round its sunken coals
    const ground = groundAt(hx, hz);
    const ring = boxShape([hx - 1, ground, hz - 1], [3, 1, 3], Kind.stone);
    for (let dz = -1; dz <= 1; dz++) for (let dx = -1; dx <= 1; dx++) if (dx || dz) mark(ring, hx + dx, ground, hz + dz);
    shapes.push(ring);
    return shapes;
  }


  return {
    /** The people, and what the town holds finer than a cell. */
    drawings: [people.renderer, props.renderer],
    /** The people as they stand now, for shots. */
    figures: walkers.figures,
    /** Whether people stand near enough to the eye to cast shadows. */
    near: (eye: readonly number[]) => town !== undefined && Math.hypot(town.hearth[0] - eye[0]!, town.hearth[2] - eye[2]!) < FOOTPRINT + 80,
    /** Sites and lays the town once the first monument stands and the land round it is known, then runs its people and smoke. */
    update(dt: number, eye: readonly number[]) {
      time += dt;
      if (!town) {
        const monument = needs.monument();
        if (!monument || !blocks.ready) return;
        const found = site(monument.x, monument.z);
        if (!found) return;
        town = plan(found.x, found.z);
        const routes = routesOf(town);
        const shapes = [...town.houses.flatMap((house) => house.shapes), ...groundworks(town, routes)];
        const [hx, hy, hz] = town.hearth.map(Math.floor) as V3;
        blocks.stamp(shapes, () => needs.put(hx, hy - 1, hz, Kind.lamp));
        props.scaffold(town.building);
        props.fire(town.hearth);
        props.woodpile(town.pile, Math.abs(town.hearth[0] - town.pile[0]) < Math.abs(town.hearth[2] - town.pile[2]));
        props.windows(town.houses.filter((house) => house !== town!.building));
        walkers.start(routes, town.hearth, town.building);
      }
      const t = town;
      if ((puffIn -= dt) <= 0) {
        puffIn = PUFF;
        for (const house of t.houses) if (house.smoke && house !== t.building) effects.smoke(house.smoke, DRIFT);
        effects.smoke([t.hearth[0], t.hearth[1] + 0.8, t.hearth[2]], DRIFT);
      }
      walkers.update(dt, needs.dusk(), standOn);
      people.update(walkers.figures, eye);
      props.update(time, needs.dusk(), eye);
    },
    standOn,
    /** The town as laid out, for shots and tests. */
    get laid() {
      return town && { hearth: town.hearth, shore: town.shore, pile: town.pile, building: town.building, houses: town.houses, roof: town.roof, floors: town.houses.map((house) => floorOf(house.plot, groundAt)) };
    },
    destroy() {
      people.destroy();
      props.destroy();
    },
  };
}
