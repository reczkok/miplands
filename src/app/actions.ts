import type { lighting, table } from '@typegpu/kit';
import * as blastsOf from '../effects/blasts.ts';
import type { Effects } from '../effects/effects.ts';
import type { Shedding } from '../effects/leaves.ts';
import type { Motes } from '../effects/motes.ts';
import { planOf, type Plan } from '../effects/felling.ts';
import type { Felling, Timber } from '../effects/timber.ts';
import { heatOf } from '../effects/mushroom.ts';
import { SHOCKS, shockOf, shockStrength } from '../effects/plume.ts';
import type * as sheetOf from '../render/sheet.ts';
import * as playerOf from '../sim/player.ts';
import * as terrainOf from '../terrain/terrain.ts';
import type * as brushesOf from '../tools/brushes.ts';
import type { Fluid } from '../water/fluid.ts';
import type * as blocksOf from '../world/blocks.ts';
import { brickKey, type Delta, lutOf, SIDE } from '../world/bricks.ts';
import { CEILING, Kind, leafy as leafKind, welling, woody } from '../world/cells.ts';
import { GROVE } from '../world/land.ts';
import type { Sources } from '../world/sources.ts';
import * as treesOf from '../world/trees.ts';

const FLASH = { intensity: 160, fades: 0.55, most: 2 };
const FUSE_LIGHTS = 2;
const SMOLDER = 18;

const BIG = {
  radius: 48,
  scale: 230,
  flash: 18,
  flashes: 0.75,
  light: 65000,
  glows: 11,
  white: 0.08,
  whitens: 0.55,
  whitest: 0.28,
  near: 300,
  burns: 430,
  shove: 30,
  shaping: 1,
  carving: 4,
};
// Big charges share the 24 lamp slots with placed lamps and small flashes
const BIG_MOST = 2;

const SHAKE = { reach: 0.35, dies: 5 };
// Sample debris materials in units of blast radius
const BITTEN = [
  [0, -0.2, 0],
  [0, -0.5, 0],
  [0.4, -0.2, 0],
  [-0.4, -0.2, 0],
  [0, -0.2, 0.4],
  [0, -0.2, -0.4],
] as const;

const SPRING = { rate: 6, reach: 1, seconds: 20 };
const WELLS = { most: 8 };

// Scale waterfall spray by churn and the drop above the surface
const SPRAY = { full: 3, near: 90, plunge: [3, 8], round: 2 } as const;

// CPU milliseconds per frame. Held brushes use the larger carving budget to keep up with input
const STAMPING = 1.5;

const CUT_REACH = 4;
/** Felled trees further than this from the eye go in one frame, without chunks or leaves */
const FELLS = 160;
/** A blast knocks trees over away from it for `lasts` seconds, out to `reach` times its radius plus `past` */
const KNOCKS = { lasts: 4, reach: 1.6, past: 12 } as const;
/** Seconds a dug cell of wood is remembered, so a tree it cuts falls with that cell in its foot */
const CUT_LASTS = 0.45;
/** Leaf blades off one dug leaf cell */
const DUG_LEAVES = 5;
/** Cells a tree's thud carries at full strength */
const THUD_NEAR = 10;
const WHOLE = Uint16Array.from({ length: SIDE ** 3 }, (_, cell) => cell);
const CALM = [0, 0, 0] as const;

type Vec = [number, number, number];

export interface Aim {
  readonly found: boolean;
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly nx: number;
  readonly ny: number;
  readonly nz: number;
}

export type Verb = 'dig' | 'place' | 'throw' | 'set' | 'big' | 'spring';

// Commands store resolved targets for replay. Older recordings can contain a spring command
export type Command =
  | { readonly command: 'dig' | 'set' | 'spring'; readonly cell: Vec }
  | { readonly command: 'place'; readonly cell: Vec; readonly kind: number }
  | { readonly command: 'throw'; readonly eye: Vec; readonly facing: Vec; readonly power?: number }
  | { readonly command: 'big'; readonly eye: Vec; readonly facing: Vec; readonly velocity: Vec }
  | { readonly command: 'tick'; readonly tick: brushesOf.Tick }
  | { readonly command: 'lift' | 'undo' | 'redo' };

export interface World {
  readonly blocks: blocksOf.Blocks;
  readonly terrain: terrainOf.Terrain;
  readonly trees: treesOf.Trees;
  readonly fluid: Fluid;
  readonly effects: Effects;
  readonly motes: Motes;
  readonly sources: Sources<table.RowId<typeof lighting.PointLight>>;
  readonly lamps: table.Table<typeof lighting.PointLight>;
  readonly sheet: ReturnType<typeof sheetOf.create>;
  readonly player: playerOf.Player;
  readonly brushes: ReturnType<typeof brushesOf.create>;
  readonly eye: readonly number[];
  readonly whiteout: { write(white: number): void };
  solid(x: number, y: number, z: number): boolean;
  shed(x: number, y: number, z: number, kind: number, count: number, options?: Shedding): void;
  /** Felled trees toppling whole, and the bark and wood chunks they break into */
  readonly timber: Pick<Timber, 'fell'>;
  partClouds?(at: readonly number[], scale: number): void;
  tell(words: string): void;
  refused(): boolean;
  answered(answer: blocksOf.Unadmitted): void;
}

export function refusalsOf(tell: (words: string) => void, edits: { readonly ready: boolean }) {
  return {
    refused() {
      // Before the edit pipeline compiles, only the near volume would reflect the edit
      if (edits.ready) return false;
      tell('The land is still getting ready');
      return true;
    },
    answered(answer: blocksOf.Unadmitted) {
      if (answer.kind === 'waiting') tell('Waiting for water room');
      else if (answer.reason === 'window-spaces') tell('The water store is full: the land takes no more changes');
    },
  };
}

// Felling sweeps exclude cells shared with standing trees and cannot undermine another tree
function takesAway(delta: Delta) {
  if (delta.opened || delta.by < 0 || delta.cause === 'sweep') return false;
  if (delta.op === undefined) return true;
  const lut = lutOf(delta.op);
  return lut.some((to, from) => from !== Kind.air && to === Kind.air);
}

export function create(world: World) {
  const { blocks, terrain, trees, fluid, effects, motes, sources, lamps, sheet, player, brushes, eye } = world;
  let selected: number = Kind.soil;
  const flashes: { row: table.RowId<typeof lighting.PointLight>; left: number; fades: number; intensity: number; heat?: boolean }[] = [];
  const fuseLights = new Map<blastsOf.Charge, table.RowId<typeof lighting.PointLight>>();
  const craters: { at: readonly number[]; left: number; since: number }[] = [];
  let shake = 0;
  let blasted = 0;

  const foreseen = new WeakMap<blastsOf.Charge, { x: number; z: number }>();
  const shaping = new Map<blastsOf.Charge, { steps: Generator<void, blocksOf.Shape[]>; shapes?: blocksOf.Shape[] }>();
  let carving = 0;
  const bursts: { at: readonly number[]; age: number; reached: boolean; white: number; flash: number }[] = [];
  const burns: terrainOf.Burn[] = [];
  const shining: Record<'blast' | 'front', [number, number, number, number]> = { blast: [0, 0, 0, 0], front: [0, 0, 0, 0] };
  let whitened = 0;
  let quake = 0;

  const sweeps: Generator<void, void>[] = [];
  // Retry off-volume bricks when streaming brings them into the CPU mirror
  const unheld = new Map<number, readonly [bx: number, by: number, bz: number]>();
  /** Felled trees whose cells leave the volume with the next sweep, and the bodies they topple as */
  let felled: { tree: treesOf.LandTree; plan?: Plan; felling: Felling }[] = [];
  /** Trunks of trees cut and not standing again, so a falling tree is not cut twice */
  const cutTrunks = new Set<string>();
  const trunkKey = (trunk: readonly [number, number]) => `${trunk[0]},${trunk[1]}`;
  /** Recent blasts, so trees they undermine fall away from them */
  const knocks: { at: readonly number[]; radius: number; left: number }[] = [];
  /** The wood cell dug last, while it is recent */
  let lastCut: { x: number; y: number; z: number; kind: number; left: number } | undefined;
  let adopted = 0;

  const changing = new Map<'sweep', blocksOf.Cell[]>();
  const putting: blocksOf.Cell[] = [];

  const blasts = blastsOf.create(
    { solid: world.solid },
    (charge) => {
      const lit = fuseLights.get(charge);
      if (lit !== undefined) {
        lamps.remove(lit);
        fuseLights.delete(charge);
      }
      if (charge.big) burstBig(charge);
      else explode(charge.position, charge.radius);
    },
    (charge, speed) => {
      if (speed > 3.5) effects.bounce(charge.position);
    },
  );

  function explode(at: readonly number[], radius: number) {
    const kinds = new Set<number>();
    for (const [dx, dy, dz] of BITTEN) {
      const kind = blocks.get(Math.floor(at[0]! + dx * radius), Math.floor(at[1]! + dy * radius), Math.floor(at[2]! + dz * radius));
      if (kind !== Kind.air) kinds.add(kind);
    }
    blocks.stamp(blastsOf.crater(at, radius, ++blasted), undefined, {
      source: { cause: 'charge', edit: 0, stroke: 0 },
      told: world.answered,
    });
    blasts.trigger(at, radius);
    knocks.push({ at: [...at], radius, left: KNOCKS.lasts });
    effects.blast(at, radius, [...kinds]);
    if (flashes.length < FLASH.most) {
      const row = lamps.add({
        position: [at[0]!, at[1]! + 1, at[2]!],
        color: [1, 0.72, 0.34],
        intensity: FLASH.intensity,
        range: radius * 6,
      });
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

  function prepare(charge: blastsOf.Charge) {
    shaping.set(charge, { steps: blastsOf.crater([0.5, 0.5, 0.5], BIG.radius, ++blasted, blastsOf.HEAVY) });
  }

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
          world.answered(answer);
        },
      },
    );

    const centre = [cell[0]! + 0.5, cell[1]!, cell[2]! + 0.5];
    blasts.trigger(centre, BIG.radius);
    knocks.push({ at: centre, radius: BIG.radius, left: KNOCKS.lasts });
    if (look.plume) {
      effects.plume(centre, BIG.scale, BIG.radius, (x, z) => terrain.surfaceAt(x, z)?.height);
      world.partClouds?.(centre, BIG.scale);
      craters.push({ at: centre, left: SMOLDER, since: 0 });
      if (craters.length > BIG_MOST) craters.shift();
    }
    if (look.burns) {
      burns.push(burnAt(centre));
      if (burns.length > terrainOf.BLASTS) burns.shift();
      terrain.burn(burns);
    }

    const away = Math.hypot(eye[0]! - centre[0]!, eye[1]! - centre[1]!, eye[2]! - centre[2]!);
    const white = BIG.whitest * Math.min(1, Math.max(0, 1 - (away - BIG.near) / (BIG.near * 5)));
    bursts.push({ at: centre, age: 0, reached: false, white, flash: look.flash });
    const row = lamps.add({
      position: [centre[0]!, centre[1]! + BIG.radius * 0.8, centre[2]!],
      color: [1, 0.72, 0.45],
      intensity: BIG.light,
      range: BIG.radius * 8,
    });
    flashes.push({ row, left: BIG.glows, fades: BIG.glows, intensity: BIG.light, heat: true });
  }

  function spreadBursts(dt: number) {
    let white = 0;
    let lit = false;
    for (let n = bursts.length - 1; n >= 0; n--) {
      const burst = bursts[n]!;
      burst.age += dt;
      const { age, at } = burst;
      const fading = age < BIG.white ? 1 : Math.max(0, 1 - (age - BIG.white) / BIG.whitens);
      white = Math.max(white, burst.white * fading * fading * (3 - 2 * fading));

      const front = shockOf(age);
      if (!lit && front < SHOCKS) {
        lit = true;
        const firstPeak = Math.exp(-((age / 0.065) ** 2));
        const secondEase = Math.min(1, Math.max(0, (age - 0.14) / (BIG.flashes * 1.4)));
        const secondPeak = age < 0.14 ? 0.24 : (1 - secondEase * secondEase * (3 - 2 * secondEase)) * 1.22;
        const flash = BIG.flash * burst.flash * (Math.max(firstPeak * 1.35, secondPeak) + 0.18 * heatOf(age));
        const { blast: shone, front: shock } = shining;
        shone[0] = at[0]!;
        shone[1] = at[1]! + BIG.scale * 0.45;
        shone[2] = at[2]!;
        shone[3] = flash;
        shock[0] = at[0]!;
        shock[1] = at[2]!;
        shock[2] = front;
        shock[3] = shockStrength(front, BIG.scale);
        sheet.setBlast(shining);
      }

      const off = Math.hypot(eye[0]! - at[0]!, eye[2]! - at[2]!);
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

    if (!lit && shining.blast[3] + shining.front[3] > 0) {
      shining.blast.fill(0);
      shining.front.fill(0);
      sheet.setBlast(shining);
    }
    if (white !== whitened) world.whiteout.write((whitened = white));
  }

  function fadeFlashes(dt: number) {
    for (let n = flashes.length - 1; n >= 0; n--) {
      const flash = flashes[n]!;
      flash.left -= dt;
      const t = Math.max(0, flash.left / flash.fades);
      const fading = flash.heat ? heatOf(flash.fades - flash.left) : t * t * t;
      if (flash.left > 0) {
        lamps.write(flash.row, {
          intensity: flash.intensity * fading,
          ...(!flash.heat && { color: [1, 0.34 + 0.38 * t, 0.08 + 0.26 * t * t] }),
        });
      } else {
        lamps.remove(flash.row);
        flashes.splice(n, 1);
      }
    }
  }

  // Scan one changed brick at a time for unsupported trunks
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

  /** The nearest recent blast that reaches `x, z`, if any */
  function knockedBy(x: number, z: number) {
    let found: readonly number[] | undefined;
    let nearest = Infinity;
    for (const { at, radius } of knocks) {
      const away = Math.hypot(at[0]! - x, at[2]! - z);
      if (away >= radius * KNOCKS.reach + KNOCKS.past || away >= nearest) continue;
      found = at;
      nearest = away;
    }
    return found;
  }

  // Keep cells shared with standing trees and preserve the stump below the cut; the rest leaves in one sweep
  async function cut(squares: readonly (readonly [number, number])[]) {
    const fallen: { tree: treesOf.LandTree; at: number }[] = [];
    for (const tree of await trees.grow(
      (await trees.ask(squares)).filter((found) => !cutTrunks.has(trunkKey(found.trunk))),
      blocks.get,
    )) {
      const at =
        tree && !cutTrunks.has(trunkKey(tree.trunk)) && blocks.holds(tree.foot[0], tree.foot[2])
          ? treesOf.cutOf(tree, blocks.get)
          : undefined;
      if (at === undefined) continue;
      cutTrunks.add(trunkKey(tree!.trunk));
      fallen.push({ tree: tree!, at });
    }
    if (fallen.length === 0) return;

    const ring = new Map<string, readonly [number, number]>();
    for (const { tree } of fallen) {
      const [sx, sz] = tree.trunk.map((v) => Math.floor(v / GROVE)) as [number, number];
      for (let dz = -4; dz <= 4; dz++) for (let dx = -4; dx <= 4; dx++) ring.set(`${sx + dx},${sz + dz}`, [sx + dx, sz + dz]);
    }
    const squaresNear = [...ring.values()];
    const asked = await trees.ask(squaresNear);
    // Every grove's trunk round the felled trees, and whether a recipe tree stands on it, as their leaves turn out from them
    const groves = new Map<string, { trunk: readonly [number, number]; recipe: boolean }>();
    asked.forEach((found, n) =>
      groves.set(`${squaresNear[n]![0]},${squaresNear[n]![1]}`, { trunk: found.trunk, recipe: found.word !== 0 }),
    );
    const near = asked.filter((found) => !cutTrunks.has(trunkKey(found.trunk)));
    const standing = (await trees.grow(near, blocks.get)).filter(
      (tree) => tree !== undefined && (!blocks.holds(tree.foot[0], tree.foot[2]) || treesOf.cutOf(tree, blocks.get) === undefined),
    ) as treesOf.LandTree[];

    const dug = lastCut;
    // The world as it stood before the cut, the wood cell dug last still in its place
    const get = (x: number, y: number, z: number) => (dug && x === dug.x && y === dug.y && z === dug.z ? dug.kind : blocks.get(x, y, z));
    const before = { get, groveAt: (sx: number, sz: number) => groves.get(`${sx},${sz}`) };
    for (const { tree, at } of fallen) {
      const others = standing.filter((other) => treesOf.meet(tree, other));
      const cy = tree.foot[1] + at;
      const cells: blocksOf.Cell[] = [];
      for (const [key, kind] of tree.cells) {
        const [x, y, z] = treesOf.cellOf(key);
        if (blocks.get(x, y, z) !== kind || !blocks.grown(x, y, z) || others.some((other) => other.kindAt(x, y, z) !== 0)) continue;
        if (y >= cy) cells.push([x, y, z, kind]);
        else put(x, y, z, kind, 'sweep');
      }

      const knock = knockedBy(tree.trunk[0] + 0.5, tree.trunk[1] + 0.5);
      const cause = knock ?? eye;
      let away: [number, number] = [tree.trunk[0] + 0.5 - cause[0]!, tree.trunk[1] + 0.5 - cause[2]!];
      const length = Math.hypot(...away);
      const turn = Math.random() * Math.PI * 2;
      away = length > 0.5 ? [away[0] / length, away[1] / length] : [Math.cos(turn), Math.sin(turn)];

      // Read before the sweep takes the cells
      const shown = Math.hypot(tree.trunk[0] + 0.5 - eye[0]!, tree.trunk[1] + 0.5 - eye[2]!) < FELLS;
      // The cell dug last falls with the tree when it was the last of the cut layer, so the trunk sits on the stump rather than over a gap
      const planCells = [...cells];
      if (
        dug &&
        dug.y === cy &&
        !leafKind(dug.kind) &&
        tree.kindAt(dug.x, dug.y, dug.z) === dug.kind &&
        blocks.get(dug.x, dug.y, dug.z) === Kind.air &&
        !others.some((other) => other.kindAt(dug.x, dug.y, dug.z) !== 0)
      )
        planCells.push([dug.x, dug.y, dug.z, dug.kind]);
      const plan = shown ? planOf(tree, cy, planCells, away, before) : undefined;
      for (const [x, y, z] of cells) put(x, y, z, Kind.air, 'sweep');
      felled.push({ tree, plan, felling: { knocked: knock !== undefined, thud: thump, standing: () => stands(tree) } });
    }
  }

  /** Whether a cut tree stands again, as when an undo brings back its cells, which lets it be cut anew */
  function stands(tree: treesOf.LandTree) {
    if (!blocks.holds(tree.foot[0], tree.foot[2]) || treesOf.cutOf(tree, blocks.get) !== undefined) return false;
    cutTrunks.delete(trunkKey(tree.trunk));
    return true;
  }

  /** A low thud from a felled tree at `at`, 0 to 1, fading with distance from the eye */
  function thump(at: readonly number[], strength: number) {
    const away = Math.hypot(eye[0]! - at[0]!, eye[1]! - at[1]!, eye[2]! - at[2]!);
    shake = Math.min(1, Math.max(shake, strength * Math.min(1, (THUD_NEAR * 2) / (away + THUD_NEAR))));
  }

  function shapeAhead(budget: number) {
    const began = performance.now();
    for (const prepared of shaping.values()) {
      while (!prepared.shapes && performance.now() - began < budget) {
        const step = prepared.steps.next();
        if (step.done) prepared.shapes = step.value;
      }
    }
  }

  function burnAt(at: readonly number[]) {
    const [x, z] = [Math.floor(at[0]!) + 0.5, Math.floor(at[2]!) + 0.5];
    return { x, z, reach: BIG.burns, seed: (x * 0.0131 + z * 0.0217) % 1 };
  }

  function foresee(charge: blastsOf.Charge) {
    const landing = blasts.landing(charge);
    if (!landing) return;
    const burn = burnAt(landing);
    const was = foreseen.get(charge);
    if (was?.x === burn.x && was.z === burn.z) return;
    foreseen.set(charge, burn);
    terrain.prepare(burn);
  }

  function quietens(charge: blastsOf.Charge) {
    if (charge.resting) return charge.fuse < 0.85;
    const [x, y, z] = charge.position as [number, number, number];
    const ground = terrain.surfaceAt(x, z)?.height;
    if (ground === undefined) return false;
    const rise = charge.velocity[1]!;
    const landing = (rise + Math.sqrt(rise * rise + 2 * blastsOf.GRAVITY * Math.max(0, y - ground))) / blastsOf.GRAVITY;
    return landing < 0.85 && Math.hypot(charge.velocity[0]!, rise - blastsOf.GRAVITY * landing, charge.velocity[2]!) > blastsOf.IMPACT;
  }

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

  function kickUp(dt: number) {
    let told = false;
    for (const event of player.events) {
      if (event.from === 'fly' && event.to === 'fly') continue;
      if (event.told === 'enteredWater') motes.splash(event.at, event.speed);
      else if (event.told === 'landed')
        motes.landed(event.at, event.from === 'glide' ? Math.max(event.speed, event.slide) : event.speed, blocks.get(...event.cell));
      else if (event.told === 'tookOff' && event.cause === 'jump') motes.tookOff(event.at, blocks.get(...event.cell));
      else continue;
      told = true;
    }
    const { slide, position } = player;
    if (told || slide === 0) return;
    const [x, , z] = position.map(Math.floor) as [number, number, number];
    motes.slid(position, slide, blocks.get(x, blocks.ground(x, z) - 1, z), slide * dt);
  }

  function edit(x: number, y: number, z: number, kind: number, cause: 'place' | 'dig') {
    blocks.place([[x, y, z, kind]], { source: { cause, edit: 0, stroke: 0 }, told: world.answered });
  }

  // Batch world edits by cause so the water solver admits them together
  function put(x: number, y: number, z: number, kind: number, cause: 'sweep') {
    let cells = changing.get(cause);
    if (!cells) changing.set(cause, (cells = []));
    cells.push([x, y, z, kind]);
  }

  function command(verb: Verb, aim: Aim = player.aim, power?: number): Command | undefined {
    if (world.refused()) return;
    const at: Vec = [...player.eye];
    const facing: Vec = [...playerOf.facing(player.yaw, player.pitch)];
    if (verb === 'throw') return power ? { command: 'throw', eye: at, facing, power } : { command: 'throw', eye: at, facing };
    if (verb === 'big') {
      const live = blasts.burning.filter((charge) => charge.big).length + flashes.filter((flash) => flash.heat).length;
      if (live < BIG_MOST) return { command: 'big', eye: at, facing, velocity: player.gliding ? [...player.velocity] : [...CALM] };
      world.tell(`${BIG_MOST} big bombs at a time`);
      return;
    }
    if (!aim.found) return;
    const cell: Vec = [aim.x, aim.y, aim.z];
    const side: Vec = [aim.x + aim.nx, aim.y + aim.ny, aim.z + aim.nz];
    switch (verb) {
      case 'dig':
        if (blocks.get(...cell) !== Kind.bedrock) return { command: 'dig', cell };
        world.tell('Bedrock: the bottom of the world');
        return;
      case 'place':
        if (side[1] >= CEILING) return void world.tell('Too high to build');
        if (welling(selected) && sources.counts.wells >= WELLS.most)
          return void world.tell(`${WELLS.most} springs and drains at most: dig one up first`);
        if (player.overlaps(...side)) return;
        return { command: 'place', cell: side, kind: selected };
      case 'set':
      case 'spring':
        return { command: verb, cell: side };
    }
  }

  // Replay uses the recorded target even if the player now aims elsewhere
  function apply(done: Command): boolean {
    switch (done.command) {
      case 'dig': {
        const [x, y, z] = done.cell;
        const kind = blocks.get(x, y, z);
        if (leafKind(kind)) world.shed(x, y, z, kind, DUG_LEAVES);
        else effects.chip(x, y, z, kind);
        if (woody(kind) && !leafKind(kind)) lastCut = { x, y, z, kind, left: CUT_LASTS };
        edit(x, y, z, Kind.air, 'dig');
        return true;
      }
      case 'place':
        effects.placed(...done.cell, done.kind);
        edit(...done.cell, done.kind, 'place');
        return true;
      case 'throw':
        blasts.throw(done.eye, done.facing, undefined, done.power);
        return true;
      case 'big':
        prepare(blasts.heave(done.eye, done.facing, done.velocity, BIG.radius));
        return true;
      case 'set':
        blasts.place(...done.cell);
        return true;
      case 'spring': {
        const [x, y, z] = done.cell;
        fluid.pour(x, z, { water: SPRING.rate, reach: SPRING.reach, seconds: SPRING.seconds, y: y + 0.5 });
        return true;
      }
      case 'tick':
        return brushes.apply(done.tick);
      case 'lift':
        brushes.lift();
        return true;
      case 'undo':
      case 'redo':
        return brushes[done.command]();
    }
  }

  return {
    command,
    apply,
    use(verb: Verb, power?: number): Command | undefined {
      const done = command(verb, player.aim, power);
      if (done) apply(done);
      return done;
    },
    blast: explode,
    setOffBig(at: readonly number[]) {
      const charge = { position: [...at], velocity: [0, 0, 0], fuse: 0, resting: true, radius: BIG.radius, big: true, bounces: 0 };
      prepare(charge);
      burstBig(charge);
    },
    put(x: number, y: number, z: number, kind: number) {
      putting.push([x, y, z, kind]);
    },
    get selected() {
      return selected;
    },
    select(kind: number) {
      selected = kind;
    },
    charges: blasts.burning,
    bursts: bursts as readonly { readonly age: number }[],

    get busy() {
      return `blasts ${blasted}, carving ${carving}, stamping ${blocks.working ? 'on' : 'off'}, bursts ${bursts.length}, water awake ${fluid.pooled.awake}`;
    },

    update(dt: number, ready: boolean) {
      for (let n = knocks.length - 1; n >= 0; n--) if ((knocks[n]!.left -= dt) <= 0) knocks.splice(n, 1);
      if (lastCut && (lastCut.left -= dt) <= 0) lastCut = undefined;

      if (ready) {
        kickUp(dt);
        blasts.update(dt);

        for (const charge of blasts.burning) {
          const hotWindow = charge.big ? 3.2 : 1.1;
          const urgency = charge.big && !charge.resting ? 0.15 : Math.min(1, Math.max(0, 1 - charge.fuse / hotWindow));
          if (!charge.big) {
            effects.fizz(charge.position, false, urgency);
          } else {
            if (!quietens(charge)) effects.fizz(charge.position, true, urgency, !charge.resting);
            else foresee(charge);
          }

          let lit = fuseLights.get(charge);
          if (lit === undefined && fuseLights.size < FUSE_LIGHTS) {
            lit = lamps.add({
              position: [charge.position[0]!, charge.position[1]! + 0.4, charge.position[2]!],
              color: [1, 0.52, 0.14],
              intensity: 3,
              range: charge.big ? 14 : 8,
            });
            fuseLights.set(charge, lit);
          }
          if (lit !== undefined) {
            const pulse = 0.65 + 0.35 * Math.sin((12 + urgency * 30) * charge.fuse);
            lamps.write(lit, {
              position: [charge.position[0]!, charge.position[1]! + (charge.big ? 0.9 : 0.4), charge.position[2]!],
              color: [1, 0.48 + 0.42 * urgency, 0.12 + 0.45 * urgency * urgency],
              intensity: ((charge.big ? 7 : 2.5) + urgency * (charge.big ? 16 : 6.5)) * pulse,
              range: charge.big ? 14 : 8,
            });
          }
        }

        for (let n = craters.length - 1; n >= 0; n--) {
          const crater = craters[n]!;
          crater.left -= dt;
          crater.since += dt;
          if (crater.since >= 0.18) {
            crater.since = 0;
            effects.embers(crater.at, BIG.radius);
          }
          if (crater.left <= 0) craters.splice(n, 1);
        }
      }

      spreadBursts(dt);
      fadeFlashes(dt);
    },

    took(deltas: readonly Delta[]) {
      const removals = deltas.filter(takesAway);
      if (removals.length > 0) sweeps.push(sweep(removals));
    },

    shake(at: number[], t: number, dt: number) {
      shake *= Math.exp(-SHAKE.dies * dt);
      quake *= Math.exp(-SHAKE.dies * 0.6 * dt);
      const jolt = shake * shake * SHAKE.reach;
      const rocked = quake * quake * SHAKE.reach * 2.5;
      for (let n = 0; n < 3; n++)
        at[n] = at[n]! + jolt * Math.sin(t * (47 + n * 13) + n * 2.1) + rocked * Math.sin(t * (41 + n * 11) + n * 1.3);
    },

    spray(played: number) {
      for (const { x, z, churn, surface } of fluid.churning()) {
        if (Math.hypot(x - eye[0]!, z - eye[2]!) > SPRAY.near) continue;
        const strength = Math.min(1, churn / SPRAY.full);
        const [cx, cz] = [Math.floor(x), Math.floor(z)];
        let over = 0;
        for (let dz = -SPRAY.round; dz <= SPRAY.round; dz++) {
          for (let dx = -SPRAY.round; dx <= SPRAY.round; dx++) over = Math.max(over, blocks.ground(cx + dx, cz + dz) - surface);
        }
        const plunge = Math.min(1, Math.max(0, (over - SPRAY.plunge[0]) / (SPRAY.plunge[1] - SPRAY.plunge[0])));
        const foot = [x, surface, z];
        motes.fall(foot, strength, plunge, played, awayFrom(cx, Math.floor(foot[1]!) + 2, cz));
      }
    },

    work(dt: number) {
      const falling = felled;
      felled = [];
      // The felled trees' cells leave the volume as they start to topple, on one frame
      const fell = () => {
        for (const { tree, plan, felling } of falling) {
          terrain.fell(...tree.trunk);
          if (plan) world.timber.fell(plan, felling);
        }
      };
      let felling = falling.length > 0;
      for (const [cause, cells] of changing) {
        // Fell the trunk only after its final sweep commits
        const after = cause === 'sweep' && felling ? fell : undefined;
        if (after) felling = false;
        blocks.place(cells, { source: { cause, edit: 0, stroke: 0 }, ...(after && { after }) });
      }
      changing.clear();
      if (felling) fell();
      if (putting.length > 0) blocks.place(putting.splice(0), { source: { cause: 'place', edit: 0, stroke: 0 }, told: world.answered });

      blocks.work(Math.min(8, Math.max(carving > 0 || brushes.stroking ? BIG.carving : STAMPING, dt * 100)));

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
        while (sweeps.length && performance.now() - began < STAMPING) {
          if (sweeps[0]!.next().done) sweeps.shift();
        }
      }
      if (!blocks.working && shaping.size) shapeAhead(BIG.shaping);
    },
  };
}
