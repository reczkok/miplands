import type { Blocks } from './blocks.ts';
import { brickKey, type Cursor, type Delta, LEAVE, SIDE, tileKey } from './bricks.ts';
import { Kind, welling } from './cells.ts';

/**
 * The land's sources: the cells that are lamps, springs and drains, as the journal of the bricks
 * tells them, wherever they are. Lamps light the land, nearest the player first, and warm the air
 * over them; springs and drains pour while they stand.
 */

/** How many lamps light the land at once. */
export const LIGHTS = 16;
/**
 * Spring and drain blocks: the water a second a spring wells on each column it reaches and a drain
 * draws, how far each reaches, and how often, in seconds, the pours are tended and the lights
 * chosen again.
 */
export const WELLS = { rate: 4, reach: 0.5, drains: 1.5, every: 0.5 };

const SOURCES: readonly number[] = [Kind.lamp, Kind.spring, Kind.drain];

/** A pour a spring or a drain keeps going: `move` keeps it on with the options it changes and says whether it still ran; `stop` ends it. */
export interface Pouring {
  move(x: number, z: number, changes: { seconds: number; reach?: number; water?: number; y?: number }): boolean;
  stop(): void;
}

/** What the sources light and pour with: a light at a cell's middle, put out by its handle; the cells whose warm air shows; and a pour, undefined while none can start. */
export interface Hooks<Light> {
  light(at: readonly [number, number, number]): Light;
  dark(light: Light): void;
  warm(cells: readonly (readonly [number, number, number])[]): void;
  stream(x: number, z: number, pour: { seconds: number; reach: number; water: number; y: number }): Pouring | undefined;
}

/**
 * A cell whose rule can make it a source: its rule, whether the rule alone says its kind, and its
 * kind as last known, undefined while it depends on land the volume has not shown; its light while
 * it is among the nearest lamps, and its pour while it runs.
 */
interface Source<Light> {
  readonly at: readonly [number, number, number];
  rule: number;
  sure: boolean;
  kind: number | undefined;
  light: Light | undefined;
  pour: Pouring | undefined;
}

/** The kind a rule makes of every cell, or undefined where it leaves some to the land under it. */
function sureOf(rule: number) {
  const air = rule & LEAVE;
  return air !== LEAVE && air === ((rule >>> 5) & LEAVE) && air === ((rule >>> 10) & LEAVE) ? air : undefined;
}

/** Whether each rule can make a cell a lamp, a spring or a drain, by rule. */
const SOURCING = Uint8Array.from({ length: 1 << 15 }, (_, rule) =>
  Number(SOURCES.includes(rule & LEAVE) || SOURCES.includes((rule >>> 5) & LEAVE) || SOURCES.includes((rule >>> 10) & LEAVE)),
);
const sourcing = (rule: number) => SOURCING[rule] === 1;

/** Creates the index of the land's sources over the blocks, reading their journal from now on. */
export function create<Light>(blocks: Blocks, hooks: Hooks<Light>) {
  const journal: Cursor = blocks.bricks.reader();
  /** The sources by brick, then by cell in it. */
  const byBrick = new Map<number, Map<number, Source<Light>>>();
  /** The sources by tile, for the warm air near a point. */
  const byTile = new Map<number, Set<Source<Light>>>();
  /** The sources whose kind the land under them decides, looked at again as each volume comes. */
  const unsure = new Set<Source<Light>>();
  const lit = new Set<Source<Light>>();
  let adopted = blocks.adopted;
  let settled = blocks.settled;
  let since = WELLS.every;
  /** Whether the lamps changed since the lights were last chosen. */
  let changed = false;

  const standing = (source: Source<Light>, kind: number) => source.kind === kind;

  /** Takes a source's kind as `kind`: a lamp no longer one goes dark, a well no longer one stops pouring. */
  function become(source: Source<Light>, kind: number | undefined) {
    if (source.kind === kind) return;
    if (source.kind === Kind.lamp || kind === Kind.lamp) changed = true;
    if (source.kind === Kind.lamp && source.light !== undefined) {
      hooks.dark(source.light);
      source.light = undefined;
      lit.delete(source);
    }
    source.pour?.stop();
    source.pour = undefined;
    source.kind = kind;
    if (kind !== undefined && welling(kind)) since = WELLS.every;
  }

  /** Works out a source's kind from its rule, or from the volume where the rule leaves it to the land and the volume knows the cell. */
  function resolve(source: Source<Light>) {
    const [x, y, z] = source.at;
    const sure = sureOf(source.rule);
    source.sure = sure !== undefined;
    if (source.sure) unsure.delete(source);
    else unsure.add(source);
    become(source, sure ?? (blocks.knows(x, y, z) ? blocks.get(x, y, z) : undefined));
  }

  function remove(source: Source<Light>, brick: Map<number, Source<Light>>, cell: number, tile: number) {
    become(source, undefined);
    unsure.delete(source);
    brick.delete(cell);
    byTile.get(tile)?.delete(source);
  }

  /** Takes a change to a brick's cells into the index. */
  function take(delta: Delta) {
    if (delta.by < 0) return;
    const key = brickKey(delta.bx, delta.by, delta.bz);
    const tile = tileKey(delta.bx, delta.bz);
    let brick = byBrick.get(key);
    // A rule laid over a brick with no source makes none unless it can itself: each rule after it is the one before with it laid over
    if (!brick && delta.op !== undefined && !sourcing(delta.op)) return;
    for (let n = 0; n < delta.cells.length; n++) {
      const [cell, rule] = [delta.cells[n]!, delta.after[n]!];
      const source = brick?.get(cell);
      if (!sourcing(rule)) {
        if (source) remove(source, brick!, cell, tile);
        continue;
      }
      if (source) {
        source.rule = rule;
        resolve(source);
        continue;
      }
      const made: Source<Light> = { at: [delta.bx * SIDE + (cell % SIDE), delta.by * SIDE + (cell >> 8), delta.bz * SIDE + ((cell >> 4) % SIDE)], rule, sure: false, kind: undefined, light: undefined, pour: undefined };
      if (!brick) byBrick.set(key, (brick = new Map()));
      brick.set(cell, made);
      let tiled = byTile.get(tile);
      if (!tiled) byTile.set(tile, (tiled = new Set()));
      tiled.add(made);
      resolve(made);
    }
    if (brick?.size === 0) byBrick.delete(key);
  }

  /** Lights the `LIGHTS` lamps nearest `[x, y, z]`, putting out the rest, and shows their warm air. */
  function choose([x, y, z]: readonly number[]) {
    const nearest: [number, Source<Light>][] = [];
    for (const tiled of byTile.values()) {
      for (const source of tiled) {
        if (!standing(source, Kind.lamp)) continue;
        const [sx, sy, sz] = source.at;
        const far = (sx + 0.5 - x!) ** 2 + (sy + 0.5 - y!) ** 2 + (sz + 0.5 - z!) ** 2;
        if (nearest.length === LIGHTS && far >= nearest[LIGHTS - 1]![0]) continue;
        let at = nearest.length;
        while (at > 0 && nearest[at - 1]![0] > far) at--;
        nearest.splice(at, 0, [far, source]);
        if (nearest.length > LIGHTS) nearest.pop();
      }
    }
    const chosen = new Set(nearest.map(([, source]) => source));
    for (const source of lit) {
      if (chosen.has(source)) continue;
      hooks.dark(source.light!);
      source.light = undefined;
      lit.delete(source);
    }
    for (const source of chosen) {
      if (lit.has(source)) continue;
      const [sx, sy, sz] = source.at;
      source.light = hooks.light([sx + 0.5, sy + 0.5, sz + 0.5]);
      lit.add(source);
    }
    hooks.warm(nearest.map(([, { at }]) => at));
    changed = false;
  }

  /** Keeps each standing spring and drain pouring, starting again a pour that ended or could not start. */
  function tend() {
    for (const tiled of byTile.values()) {
      for (const source of tiled) {
        if (source.kind === undefined || !welling(source.kind)) continue;
        const [x, y, z] = source.at;
        const spring = source.kind === Kind.spring;
        const pour = { seconds: Number.POSITIVE_INFINITY, reach: spring ? WELLS.reach : WELLS.drains, water: spring ? WELLS.rate : -WELLS.rate, y: y + 1.5 };
        if (!source.pour?.move(x + 0.5, z + 0.5, pour)) source.pour = hooks.stream(x + 0.5, z + 0.5, pour);
      }
    }
  }

  return {
    /**
     * Reads the journal's changes since the last frame, and the cells a new volume shows of the
     * sources the land decides; then, every `WELLS.every` seconds or once the lamps change, lights
     * the lamps nearest `player`, and tends the pours.
     */
    update(dt: number, player: readonly number[]) {
      journal.take((deltas) => {
        for (const delta of deltas) take(delta);
      });
      if (blocks.adopted !== adopted || blocks.settled !== settled) {
        adopted = blocks.adopted;
        settled = blocks.settled;
        for (const source of unsure) {
          const [x, y, z] = source.at;
          if (blocks.knows(x, y, z)) become(source, blocks.get(x, y, z));
        }
      }
      since += dt;
      if (changed || since >= WELLS.every) choose(player);
      if (since < WELLS.every) return;
      since = 0;
      tend();
    },

    /** Calls `visit` for each lamp standing over the columns from `x0, z0` up to, not including, `x1, z1`. */
    lamps(x0: number, z0: number, x1: number, z1: number, visit: (x: number, y: number, z: number) => void) {
      for (let bz = Math.floor(z0 / SIDE); bz * SIDE < z1; bz++) {
        for (let bx = Math.floor(x0 / SIDE); bx * SIDE < x1; bx++) {
          const tiled = byTile.get(tileKey(bx, bz));
          if (!tiled) continue;
          for (const source of tiled) {
            const [x, y, z] = source.at;
            if (standing(source, Kind.lamp) && x >= x0 && x < x1 && z >= z0 && z < z1) visit(x, y, z);
          }
        }
      }
    },

    /** How many springs and drains stand, and how many of them pour; and how many lamps stand, and how many are lit. */
    get counts() {
      let [wells, pouring, lamps] = [0, 0, 0];
      for (const tiled of byTile.values()) {
        for (const source of tiled) {
          if (source.kind === Kind.lamp) lamps++;
          else if (source.kind !== undefined && welling(source.kind)) {
            wells++;
            if (source.pour) pouring++;
          }
        }
      }
      return { wells, pouring, lamps, lit: lit.size };
    },

    /** Stops reading the journal, puts out the lights and ends the pours. */
    destroy() {
      journal.close();
      for (const tiled of byTile.values()) for (const source of tiled) become(source, undefined);
    },
  };
}

export type Sources<Light> = ReturnType<typeof create<Light>>;
