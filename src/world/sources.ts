import type { Blocks } from './blocks.ts';
import { brickKey, type Cursor, type Delta, LEAVE, SIDE, SIDE_SHIFT, tileKey } from './bricks.ts';
import { Kind, welling } from './cells.ts';

export const LIGHTS = 16;
/**
 * Spring and drain blocks: the water a second a spring wells on each column it reaches and a drain
 * draws, how far each reaches, and how often, in seconds, the pours are tended and the lights
 * chosen again.
 */
export const WELLS = { rate: 4, reach: 0.5, drains: 1.5, every: 0.5 };

const SOURCES: readonly number[] = [Kind.lamp, Kind.spring, Kind.drain];

/** move returns false when the pour is no longer active */
export interface Pouring {
  move(x: number, z: number, changes: { seconds: number; reach?: number; water?: number; y?: number }): boolean;
  stop(): void;
}

export interface Hooks<Light> {
  light(at: readonly [number, number, number]): Light;
  dark(light: Light): void;
  warm(cells: readonly (readonly [number, number, number])[]): void;
  stream(x: number, z: number, pour: { seconds: number; reach: number; water: number; y: number }): Pouring | undefined;
}

interface Source<Light> {
  readonly at: readonly [number, number, number];
  rule: number;
  sure: boolean;
  kind: number | undefined;
  light: Light | undefined;
  pour: Pouring | undefined;
}

/** A rule has a definite kind only if every possible input yields that kind */
function sureOf(rule: number) {
  const air = rule & LEAVE;
  return air !== LEAVE && air === ((rule >>> 5) & LEAVE) && air === ((rule >>> 10) & LEAVE) ? air : undefined;
}

/** Precompute whether a rule can produce a lamp, spring or drain */
const SOURCING = Uint8Array.from({ length: 1 << 15 }, (_, rule) =>
  Number(SOURCES.includes(rule & LEAVE) || SOURCES.includes((rule >>> 5) & LEAVE) || SOURCES.includes((rule >>> 10) & LEAVE)),
);
const sourcing = (rule: number) => SOURCING[rule] === 1;

export function create<Light>(blocks: Blocks, hooks: Hooks<Light>) {
  const journal: Cursor = blocks.bricks.reader();
  const byBrick = new Map<number, Map<number, Source<Light>>>();
  const byTile = new Map<number, Set<Source<Light>>>();

  /** Revisit terrain-dependent rules when a new CPU volume arrives */
  const unsure = new Set<Source<Light>>();
  const lit = new Set<Source<Light>>();
  let adopted = blocks.adopted;
  let settled = blocks.settled;
  let since = WELLS.every;
  let changed = false;

  const standing = (source: Source<Light>, kind: number) => source.kind === kind;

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

  /** Resolve conditional rules only where the volume knows the edited cell */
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

  function take(delta: Delta) {
    if (delta.by < 0) return;
    const key = brickKey(delta.bx, delta.by, delta.bz);
    const tile = tileKey(delta.bx, delta.bz);
    let brick = byBrick.get(key);

    // Composition cannot introduce a source when neither the brick nor the new rule can produce one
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
      const made: Source<Light> = {
        at: [
          delta.bx * SIDE + (cell % SIDE),
          delta.by * SIDE + (cell >> (2 * SIDE_SHIFT)),
          delta.bz * SIDE + ((cell >> SIDE_SHIFT) % SIDE),
        ],
        rule,
        sure: false,
        kind: undefined,
        light: undefined,
        pour: undefined,
      };
      if (!brick) byBrick.set(key, (brick = new Map()));
      brick.set(cell, made);
      let tiled = byTile.get(tile);
      if (!tiled) byTile.set(tile, (tiled = new Set()));
      tiled.add(made);
      resolve(made);
    }
    if (brick?.size === 0) byBrick.delete(key);
  }

  /** Limit active lights to the nearest lamps */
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

  /** A finished pour can restart while its spring or drain still exists */
  function tend() {
    for (const tiled of byTile.values()) {
      for (const source of tiled) {
        if (source.kind === undefined || !welling(source.kind)) continue;
        const [x, y, z] = source.at;
        const spring = source.kind === Kind.spring;
        const pour = {
          seconds: Number.POSITIVE_INFINITY,
          reach: spring ? WELLS.reach : WELLS.drains,
          water: spring ? WELLS.rate : -WELLS.rate,
          y: y + 1.5,
        };
        if (!source.pour?.move(x + 0.5, z + 0.5, pour)) source.pour = hooks.stream(x + 0.5, z + 0.5, pour);
      }
    }
  }

  return {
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

    /** Visit lamps inside the half-open column bounds */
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

    destroy() {
      journal.close();
      for (const tiled of byTile.values()) for (const source of tiled) become(source, undefined);
    },
  };
}

export type Sources<Light> = ReturnType<typeof create<Light>>;
