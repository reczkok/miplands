import { cameras, instances, meshPool } from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { randf } from '@typegpu/noise';
import tgpu, { d, std, type TgpuRoot } from 'typegpu';
import { quat } from 'wgpu-matrix';
import { Kind } from './cells.ts';
import { HANDOVER } from './faces.ts';
import type { Planned } from './civic.ts';
import { levelAt, windowLight } from './households.ts';
import { nightLook } from './look.ts';
import { cellOf, STOREY, type House } from './houses.ts';
import { COLORS } from './land.ts';

/**
 * What the town holds that is finer or farther than its cells: the scaffold round the house being
 * built, the hearth's fire, its stores' piles that show what they hold, its fields' crops, and a glow
 * over the hearth from afar; and, in a set of their own, a stand-in for each lived-in house, walls
 * and a gabled roof just over its cells, with a pane over each window that swells with distance so
 * the town reads as lights from the air at night. The stand-ins come in as the volume gives way to
 * level 0's ring, over the same band and by a dither that moves on each frame as the terrain's
 * does, and cast no shadow, which the houses' cells and columns cast.
 */

type V3 = [number, number, number];
type Q = ReturnType<typeof quat.create>;

/** Rows at most: scaffold, fire, logs and stock; the fields' crops; and stand-ins and window panes. */
const CAPACITY = 16384;
const CROPS_AT_MOST = 8192;
const STAND_INS = 2048;
/** Nearer than this the hearth's fire shows its own light, and its glow stands aside. */
const GLOWS_FROM = 52;
/** How far a stand-in stands proud of the cells it covers, so it hides level 0's columns there. */
const PROUD = 0.04;
/** How a glow swells with distance, in cells across a cell away, so it stays a few pixels wide; and its least size. */
const GLOW_GROWTH = 0.005;
const GLOW_LEAST = 0.85;
/** How far a far pane stands off its wall with the night looks, past the eaves' one-cell overhang. */
const EAVE_CLEAR = 1.1;
const HEARTH_GROWTH = 0.0016;
const POLE = 0.16;
const BOARD = 0.09;
const WOOD: V3 = [0.24, 0.15, 0.08];
const WEATHERED: V3 = [0.3, 0.24, 0.17];
const BARK: V3 = [0.13, 0.085, 0.05];
const STRAW: V3 = [0.3, 0.23, 0.09];
const CRATE: V3 = [0.34, 0.24, 0.13];
const SEAM: V3 = [0.12, 0.08, 0.05];
const DRESSED: V3 = [0.21, 0.2, 0.19];
const BAND: V3 = [0.12, 0.09, 0.05];
/** What a crate of food holds, seen over its rim: apples, turnips, grain and fish. */
const PRODUCE: V3[] = [
  [0.33, 0.06, 0.04],
  [0.38, 0.34, 0.24],
  [0.36, 0.27, 0.09],
  [0.28, 0.3, 0.31],
];
/** Dyed awnings for the market's stalls, and the goods laid out on them. */
const AWNINGS: V3[] = [
  [0.34, 0.08, 0.05],
  [0.36, 0.25, 0.06],
  [0.09, 0.14, 0.26],
];
/** Shutters' paint, a house's own. */
const PAINTS: V3[] = [
  [0.2, 0.12, 0.07],
  [0.12, 0.17, 0.11],
  [0.11, 0.13, 0.18],
  [0.26, 0.2, 0.13],
];
/**
 * A field at each stage: the ridges' earth, and the stems' height and colour, with ears on top
 * when ripe: tilled and bare, sown and sprouting, in leaf, ripe, and cut to stubble.
 */
const CROPS: { earth: V3; height: number; color: V3; ears?: V3 }[] = [
  { earth: [0.11, 0.07, 0.045], height: 0, color: [0, 0, 0] },
  { earth: [0.11, 0.07, 0.045], height: 0.14, color: [0.09, 0.16, 0.05] },
  { earth: [0.13, 0.09, 0.055], height: 0.55, color: [0.06, 0.12, 0.03] },
  { earth: [0.15, 0.11, 0.07], height: 0.78, color: [0.3, 0.23, 0.08], ears: [0.42, 0.32, 0.11] },
  { earth: [0.17, 0.13, 0.08], height: 0.13, color: [0.3, 0.24, 0.12] },
];

/** What a pile holds, which gives its look. */
export type Stock = 'logs' | 'stone' | 'reed' | 'food';

/** A pile that shows how much it holds, a row to each unit up to its room. */
export interface Pile {
  readonly room: number;
  show(count: number): void;
  remove(): void;
}

/** A field's crop, a tuft to each cell, all at one stage of `CROPS`. */
export interface Crop {
  stage(n: number): void;
  remove(): void;
}
const FLAMES: V3[] = [
  [2.4, 0.95, 0.2],
  [2, 0.65, 0.1],
  [2.8, 1.45, 0.45],
];
export const WINDOW_GLOW: V3 = [1.4, 0.87, 0.46];
const HEARTH_GLOW: V3 = [2.2, 0.9, 0.2];
const UP: V3 = [0, 1, 0];
const colorOf = (kind: number): V3 => [COLORS[kind]!.x, COLORS[kind]!.y, COLORS[kind]!.z];
/** Colours mixed by their shares, as a wall of several kinds reads from afar. */
const mixOf = (...parts: [V3, number][]): V3 => [0, 1, 2].map((n) => parts.reduce((sum, [color, share]) => sum + color[n]! * share, 0)) as V3;

/**
 * A gable: a box with its top drawn in to a ridge along z, so its sides slope at 45 degrees over a
 * base as wide as it is tall twice, and its ends are triangles.
 */
export const gable = meshes.map(meshes.box(), meshes.Vertex, (corner) => {
  'use gpu';
  const top = corner.position.y > 0;
  const sloped = std.normalize(d.vec3f(corner.normal.x, 1, 0));
  const normal = std.select(corner.normal, sloped, std.abs(corner.normal.x) > 0.5);
  return meshes.Vertex({ position: d.vec3f(std.select(corner.position.x, 0, top), corner.position.y, corner.position.z), normal, uv: corner.uv });
});

/** The frame count the stand-ins' dither moves on by. */
const ticks = tgpu.accessor(d.u32);

/**
 * A stand-in's row: shown at a pixel past the volume's hand-over band, by a threshold that moves
 * each frame; within the band, at a share that grows as the volume's falls.
 */
const StandIn = instances.define('StandIn', {
  coverage: (point) => {
    'use gpu';
    const off = std.abs(point.position - cameras.current.$.position);
    const reach = std.max(std.max(off.x, off.z), off.y);
    const shown = std.saturate((reach - HANDOVER[0]) / (HANDOVER[1] - HANDOVER[0]));
    randf.seed4(d.vec4f(std.floor(point.position * 16), d.f32(ticks.$ % 64)));
    return std.select(d.f32(0), d.f32(1), randf.sample() < shown);
  },
});

interface Glow {
  id: instances.Id | instances.Id<typeof StandIn>;
  at: V3;
  /** Its size as last written, 0 while hidden. */
  size: number;
  growth: number;
  least: number;
  light: V3;
  /** Whether it shows only once the dusk lights the windows, and how lit it was last written. */
  dusk: boolean;
  lit: number;
}

interface StandIn {
  ids: instances.Id<typeof StandIn>[];
  sizes: V3[];
  shown: boolean;
}

export function create(root: TgpuRoot) {
  const cube = meshes.box();
  const pool = meshPool.create(root, meshPool.roomFor([cube, gable]));
  const box = pool.add(cube);
  const roofed = pool.add(gable);
  const set = instances.create(root, pool, { capacity: CAPACITY });
  const crops = instances.create(root, pool, { capacity: CROPS_AT_MOST });
  const outer = instances.create(root, pool, { kind: StandIn, capacity: STAND_INS });
  const frames = root.createUniform(d.u32);
  let frame = 0;
  const { scale, emission } = set.fields;
  const spin = quat.create();
  const along = [0, 0, 0] as V3;
  const fire: { id: instances.Id; size: V3; heat: V3; phase: number }[] = [];
  /** The hearth's glow, and each house's window panes. */
  const glows = new Map<'hearth', Glow[]>();
  const panes = new Map<House, Glow[]>();
  const standIns = new Map<House, StandIn>();
  /** Each lived-in house's shutters, closed or folded back beside its windows, and whether they stand open. */
  const shutters = new Map<House, { leaves: { id: instances.Id; open: V3; closed: V3 }[]; open: boolean }>();
  /** Each lived-in house's door leaf: its hinge, the ways across and out of its doorway, and how far it stands open, in radians. */
  const doors = new Map<House, { id: instances.Id; hinge: V3; across: [number, number]; out: [number, number]; angle: number }>();
  /** The market's stalls, each its parts and their sizes, and whether it is up. */
  const stalls: { parts: { id: instances.Id; size: V3 }[]; up: boolean }[] = [];
  let scaffolding: instances.Id[] = [];

  /** A block from `a` to `b`, `w` by `d` across. */
  const beam = (a: readonly number[], b: readonly number[], w: number, d: number, color: V3, mesh = box) => {
    along[0] = b[0]! - a[0]!;
    along[1] = b[1]! - a[1]!;
    along[2] = b[2]! - a[2]!;
    const length = Math.hypot(...along);
    quat.rotationTo(UP, [along[0] / length, along[1] / length, along[2] / length], spin);
    return set.add(mesh, { position: [(a[0]! + b[0]!) / 2, (a[1]! + b[1]!) / 2, (a[2]! + b[2]!) / 2], rotation: [...spin], scale: [w, length, d], color, roughness: 0.85 });
  };

  /**
   * Shows or hides a glow by the eye's distance, its size kept to a few steps so a steady eye
   * writes nothing; past `from` cells, or at any distance with none.
   */
  const showGlow = (glow: Glow, eye: readonly number[], on: boolean, sized: typeof scale | typeof outer.fields.scale, from = 0) => {
    const far = Math.hypot(glow.at[0] - eye[0]!, glow.at[1] - eye[1]!, glow.at[2] - eye[2]!);
    const wanted = on && far > from ? Math.max(glow.least, Math.round(far * glow.growth * 8) / 8) : 0;
    if (wanted === glow.size) return;
    glow.size = wanted;
    // Past its least size a glow is a cube, so it shows from over the town as well as from the side
    sized.set(glow.id as never, wanted, wanted, wanted > glow.least ? wanted : wanted * 0.2);
  };

  /** Swings a house's door leaf in about its hinge, `angle` radians from shut. */
  const swing = (house: House, angle: number) => {
    const door = doors.get(house);
    if (!door || Math.abs(door.angle - angle) < 0.02) return;
    door.angle = angle;
    const [ax, az] = door.across;
    const [ox, oz] = door.out;
    const [dx, dz] = [ax * Math.cos(angle) - ox * Math.sin(angle), az * Math.cos(angle) - oz * Math.sin(angle)];
    set.write(door.id, { position: [door.hinge[0] + dx * 0.45, door.hinge[1], door.hinge[2] + dz * 0.45], rotation: [...quat.fromAxisAngle(UP, Math.atan2(-dz, dx), spin)] });
  };

  /** Two shutter leaves to each of a house's windows, folded back flat beside it or closed over it, in the house's own paint. */
  const shutter = (house: House, windows: House['windows'], open: boolean) => {
    const { plot } = house;
    const paint = PAINTS[((((plot.x * 73856093) ^ (plot.z * 19349663)) >>> 0) % 997) % PAINTS.length]!;
    shutters.set(house, {
      open,
      leaves: windows.flatMap((window) => {
        const [ox, oz] = window.out;
        const [tx, tz] = [oz, -ox];
        const rotation = quat.fromAxisAngle(UP, Math.atan2(ox, oz), quat.create());
        return [-1, 1].map((side) => {
          const at = (spread: number): V3 => [window.at[0] + ox * 0.035 + tx * side * spread, window.at[1], window.at[2] + oz * 0.035 + tz * side * spread];
          const [opened, closed] = [at(0.76), at(0.25)];
          return { id: set.add(box, { position: open ? opened : closed, rotation: Array.from(rotation), scale: [0.48, 0.92, 0.06], color: paint, roughness: 0.85 }), open: opened, closed };
        });
      }),
    });
  };

  return {
    renderer: set.renderer(),
    /** The fields' crops, thousands of rows too low to cast a shadow worth drawing, in colour passes only. */
    crops: crops.renderer(),
    /** The stand-ins and window panes, drawn in colour passes only. */
    outer: outer.renderer().pipe((cfg) => cfg.with(ticks, frames)),

    /**
     * Stands a scaffold round a house being built: poles at its corners and along its front and a
     * side, ledgers, a walk of boards a storey up along the front, a ladder, and beams and stones
     * laid by in front of it. Takes down the last one first.
     */
    scaffold(house: House) {
      for (const id of scaffolding) set.remove(id);
      scaffolding = [];
      const add = (id: instances.Id) => scaffolding.push(id);
      const { plot, floor } = house;
      /** A point in the plot's cells, `u` across and `v` back from the middle of its first cell. */
      const world = (u: number, y: number, v: number): V3 => {
        const [x, z] = cellOf(plot, u, v);
        return [x + 0.5, y, z + 0.5];
      };
      const [W, D] = [plot.width, plot.depth];
      const top = floor + STOREY * plot.storeys + 2.2;
      const out = -0.85;
      const posts: [number, number][] = [];
      for (let u = out; u <= W - 1 - out + 0.01; u += (W - 1 - 2 * out) / Math.max(1, Math.round((W - 1 - 2 * out) / 2.5))) posts.push([u, out]);
      for (let v = out + 2.5; v <= D - 1 - out + 0.01; v += 2.5) posts.push([W - 1 - out, v]);
      for (const [u, v] of posts) add(beam(world(u, floor - 1, v), world(u, top, v), POLE, POLE, WEATHERED));
      for (let y = floor + 1.6; y < top - 0.4; y += 1.5) {
        add(beam(world(out, y, out), world(W - 1 - out, y, out), POLE * 0.8, POLE * 0.8, WEATHERED));
        add(beam(world(W - 1 - out, y, out), world(W - 1 - out, y, D - 1 - out), POLE * 0.8, POLE * 0.8, WEATHERED));
      }
      // The walk: boards laid along the front a storey up, its top where the builders stand
      for (const v of [out - 0.15, out + 0.2]) add(beam(world(out - 0.3, floor + 2.95, v), world(W - 1 - out + 0.3, floor + 2.95, v), 0.33, BOARD, WOOD));
      // A brace across the front, and a ladder up to the walk at its left end
      add(beam(world(out, floor - 1, out), world(out + 2.5, floor + 2.85, out), POLE * 0.7, POLE * 0.7, WEATHERED));
      const [l0, l1] = [world(out - 0.4, floor - 1, out - 1.2), world(out - 0.4, floor + 3.6, out - 0.2)];
      for (const s of [-0.25, 0.25]) add(beam([l0[0] + s, l0[1], l0[2]], [l1[0] + s, l1[1], l1[2]], 0.08, 0.08, WOOD));
      for (let k = 1; k < 9; k++) {
        const t = k / 9;
        const at = [l0[0] + (l1[0] - l0[0]) * t, l0[1] + (l1[1] - l0[1]) * t, l0[2] + (l1[2] - l0[2]) * t];
        add(beam([at[0]! - 0.27, at[1]!, at[2]!], [at[0]! + 0.27, at[1]!, at[2]!], 0.05, 0.05, WOOD));
      }
    },

    /** Takes the scaffold down. */
    unscaffold() {
      for (const id of scaffolding) set.remove(id);
      scaffolding = [];
    },

    /**
     * A pile of `stock` on the ground at `at`, its long side along x or z, that shows what it
     * holds, from empty to its room, a unit at a time from the bottom: logs stacked in rows
     * narrowing upwards; dressed stones in courses on a pallet, bonded; tied bundles of reed leant
     * on a rack from both sides; or crates of food with plank seams, corner posts and what they hold
     * over the rim. The pallet and the rack stand while empty.
     */
    pile(stock: Stock, at: readonly number[], alongX: boolean, room: number): Pile {
      const [x, y, z] = [at[0]! + 0.5, at[1]!, at[2]! + 0.5];
      /** A point `a` along the pile's long side and `c` across it, `h` up. */
      const place = (a: number, h: number, c: number): V3 => (alongX ? [x + a, y + h, z + c] : [x + c, y + h, z + a]);
      const facing = quat.fromAxisAngle(UP, alongX ? 0 : Math.PI / 2, quat.create());
      /** Parts that stand however much the pile holds. */
      const fixed: instances.Id[] = [];
      const stand = (position: V3, size: V3, color: V3, mesh = box, rotation: ArrayLike<number> = facing) => fixed.push(set.add(mesh, { position, rotation: Array.from(rotation), scale: size, color, roughness: 0.9 }));
      /** A unit's parts, shown together. */
      const units: { id: instances.Id; size: V3 }[][] = [];
      let unit: { id: instances.Id; size: V3 }[] = [];
      const part = (mesh: typeof box, position: V3, size: V3, color: V3, rotation: ArrayLike<number> = facing) => unit.push({ id: set.add(mesh, { position, rotation: Array.from(rotation), scale: 0, color, roughness: 0.9 }), size });
      const next = () => {
        units.push(unit);
        unit = [];
      };
      const shade = (color: V3, k: number): V3 => {
        const f = 0.9 + ((k * 37) % 7) * 0.035;
        return [color[0] * f, color[1] * f, color[2] * f];
      };
      /** A turn about the up axis, as the pile faces, plus `yaw`. */
      const turned = (yaw: number) => quat.fromAxisAngle(UP, yaw + (alongX ? 0 : Math.PI / 2), quat.create());
      if (stock === 'logs') {
        const lying = quat.rotationTo(UP, alongX ? [1, 0, 0] : [0, 0, 1], quat.create());
        const bottom = Math.max(4, Math.ceil(Math.sqrt(room * 2)));
        for (let rows = 0; units.length < room; rows++) {
          const row = rows % bottom;
          const stack = Math.floor(rows / bottom);
          const count = bottom - row;
          for (let n = 0; n < count && units.length < room; n++) {
            part(box, place(stack * 2.1, 0.21 + row * 0.36, (n - (count - 1) / 2) * 0.42), [0.4, 1.8, 0.4], n % 2 ? BARK : [BARK[0] * 1.2, BARK[1] * 1.15, BARK[2]], lying);
            next();
          }
        }
      } else if (stock === 'stone') {
        // A pallet of three boards, then courses of three blocks along by two across, each course set half a block over
        const courses = Math.ceil(room / 6);
        const long = 3 * 0.64;
        for (const c of [-0.3, 0, 0.3]) stand(place(0.64, 0.05, c), [long + 0.2, 0.1, 0.24], WEATHERED);
        for (let course = 0; course < courses; course++) {
          const offset = course % 2 ? 0.16 : -0.16;
          for (let n = 0; n < 6 && units.length < room; n++) {
            const [a, c] = [(n % 3) * 0.64 + offset, (Math.floor(n / 3) - 0.5) * 0.4];
            part(box, place(a, 0.1 + 0.18 + course * 0.37, c), [0.6, 0.34, 0.37], shade(DRESSED, course * 6 + n), turned(((course * 6 + n) % 3) * 0.015 - 0.015));
            next();
          }
        }
      } else if (stock === 'reed') {
        // A rack: a trestle at each end and two rails, with bundles leant on the top rail from either side
        const per = Math.ceil(room / 2);
        const long = per * 0.34 + 0.3;
        for (const a of [-0.15, long - 0.15]) {
          for (const lean of [-1, 1]) {
            const tip = quat.fromAxisAngle([1, 0, 0], -lean * 0.3, quat.create());
            stand(place(a, 0.6, lean * 0.17), [0.09, 1.25, 0.09], WEATHERED, box, quat.multiply(facing, tip, quat.create()));
          }
        }
        for (const h of [1.12, 0.4]) stand(place(long / 2 - 0.15, h, 0), [long + 0.2, 0.08, 0.08], WOOD);
        for (let n = 0; units.length < room; n++) {
          const side = n % 2 ? 1 : -1;
          const a = Math.floor(n / 2) * 0.34 + 0.1;
          const rotation = quat.fromAxisAngle(alongX ? [1, 0, 0] : [0, 0, 1], (alongX ? -1 : 1) * side * 0.3, quat.create());
          // The bundle's foot out from the rack, its head against the top rail, tied two thirds up, its tops paler
          const foot = 0.45 * side;
          const along = (t: number): V3 => place(a, 0.05 + 1.35 * t * Math.cos(0.3), foot - side * 1.35 * t * Math.sin(0.3));
          part(box, along(0.42), [0.28, 1.0, 0.28], shade(STRAW, n), rotation);
          part(box, along(0.88), [0.26, 0.32, 0.26], [STRAW[0] * 1.25, STRAW[1] * 1.22, STRAW[2] * 1.1], rotation);
          part(box, along(0.66), [0.3, 0.07, 0.3], BAND, rotation);
          next();
        }
      } else {
        // Crates two across and on along, two high: planked with seams, corner posts, and what each holds over its rim
        for (let n = 0; units.length < room; n++) {
          const layer = Math.floor(n / 4) % 2;
          const k = n % 4;
          const a = (k % 2) * 0.72 + Math.floor(n / 8) * 1.5;
          const c = (Math.floor(k / 2) - 0.5) * 0.72;
          const h = 0.3 + layer * 0.62;
          const yaw = turned(((n * 3) % 5) * 0.03 - 0.06);
          part(box, place(a, h, c), [0.6, 0.6, 0.6], shade(CRATE, n), yaw);
          for (const band of [-0.1, 0.1]) part(box, place(a, h + band, c), [0.615, 0.025, 0.615], SEAM, yaw);
          for (const [pa, pc] of [[-0.28, -0.28], [0.28, -0.28], [-0.28, 0.28], [0.28, 0.28]] as const) part(box, place(a + pa, h, c + pc), [0.08, 0.62, 0.08], WEATHERED, yaw);
          part(box, place(a, h + 0.29, c), [0.5, 0.06, 0.5], PRODUCE[n % PRODUCE.length]!, yaw);
          next();
        }
      }
      let shown = 0;
      return {
        room,
        show(count: number) {
          const want = Math.max(0, Math.min(room, Math.round(count)));
          if (want === shown) return;
          for (let n = Math.min(want, shown); n < Math.max(want, shown); n++) for (const { id, size } of units[n]!) scale.set(id, ...(n < want ? size : ([0, 0, 0] as V3)));
          shown = want;
        },
        remove() {
          for (const id of [...fixed, ...units.flat().map(({ id }) => id)]) set.remove(id);
          units.length = 0;
          fixed.length = 0;
        },
      };
    },

    /**
     * A crop over a field's cells: a ridge of earth down the middle of each cell's row, along x or
     * z, with furrows between, and three stems on each ridge's cell, with ears when ripe; all at one
     * stage of `CROPS`, the earth darker while fresh.
     */
    crop(cells: readonly V3[], alongX: boolean): Crop {
      const ridges = cells.map(([x, y, z]) => crops.add(box, { position: [x + 0.5, y + 0.06, z + 0.5], scale: alongX ? [1.0, 0.12, 0.5] : [0.5, 0.12, 1.0], color: CROPS[0]!.earth, roughness: 1 }));
      const stems = cells.flatMap((cell) => [-0.25, 0.25].map((along) => ({ cell, along, stem: crops.add(box, { position: [cell[0] + 0.5, cell[1], cell[2] + 0.5], scale: 0, color: CROPS[1]!.color, roughness: 0.95 }), ear: crops.add(box, { position: [cell[0] + 0.5, cell[1], cell[2] + 0.5], scale: 0, color: [0, 0, 0], roughness: 0.9 }) })));
      let at = -1;
      return {
        stage(n: number) {
          if (n === at) return;
          at = n;
          const { earth, color, height: tall, ears } = CROPS[n]!;
          ridges.forEach((id, k) => {
            const vary = 0.92 + (((k * 2654435761) >>> 0) % 13) * 0.012;
            crops.fields.color.set(id, earth[0] * vary, earth[1] * vary, earth[2] * vary);
          });
          stems.forEach(({ cell: [x, y, z], along, stem, ear }, k) => {
            // Each stem a little taller or shorter, lighter or darker, and set aside, than its neighbours
            const vary = ((((x * 73856093) ^ (z * 19349663) ^ (k * 83492791)) >>> 0) % 997) / 997;
            const height = tall * (0.8 + 0.4 * vary);
            const shade = 0.85 + 0.3 * ((vary * 7) % 1);
            const wide = 0.14 + 0.08 * ((vary * 5) % 1);
            const aside = (((vary * 3) % 1) - 0.5) * 0.14;
            const [ox, oz] = alongX ? [along, aside] : [aside, along];
            const base = y + 0.12;
            crops.fields.position.set(stem, x + 0.5 + ox, base + height / 2, z + 0.5 + oz);
            crops.fields.scale.set(stem, height ? wide : 0, height, height ? wide : 0);
            crops.fields.color.set(stem, color[0] * shade, color[1] * shade, color[2] * shade);
            crops.fields.position.set(ear, x + 0.5 + ox, base + height + 0.08, z + 0.5 + oz);
            crops.fields.scale.set(ear, ears ? wide * 1.3 : 0, ears ? 0.2 : 0, ears ? wide * 1.3 : 0);
            if (ears) crops.fields.color.set(ear, ears[0] * shade, ears[1] * shade, ears[2] * shade);
          });
        },
        remove() {
          for (const id of [...ridges, ...stems.flatMap(({ stem, ear }) => [stem, ear])]) crops.remove(id);
        },
      };
    },

    /**
     * A market stall at `at`, its front to `face`: a planked counter on legs, posts taller at the
     * back, a dyed awning sloping to a hem over the front, and goods laid out, hidden until it goes up.
     */
    stall(k: number, at: readonly number[], face: readonly number[]) {
      const [x, y, z] = at as V3;
      const yaw = Math.atan2(face[0]! - x, face[1]! - z);
      const facing = quat.fromAxisAngle(UP, yaw, quat.create());
      // A point `a` along the counter and `f` towards its front, `h` up
      const [fx, fz] = [Math.sin(yaw), Math.cos(yaw)];
      const place = (a: number, h: number, f: number): V3 => [x + fz * a + fx * f, y + h, z - fx * a + fz * f];
      const parts: { id: instances.Id; size: V3 }[] = [];
      const add = (mesh: typeof box, position: V3, size: V3, color: V3, rotation: ArrayLike<number> = facing) => parts.push({ id: set.add(mesh, { position, rotation: Array.from(rotation), scale: 0, color, roughness: 0.85 }), size });
      const awning = AWNINGS[k % AWNINGS.length]!;
      add(box, place(0, 0.86, 0), [2.0, 0.08, 0.9], WOOD);
      add(box, place(0, 0.5, 0.42), [2.0, 0.6, 0.05], WEATHERED);
      for (const a of [-0.92, 0.92]) {
        add(box, place(a, 1.15, -0.42), [0.09, 2.3, 0.09], WEATHERED);
        add(box, place(a, 0.95, 0.42), [0.09, 1.9, 0.09], WEATHERED);
      }
      const slope = quat.multiply(facing, quat.fromAxisAngle([1, 0, 0], 0.32, quat.create()), quat.create());
      add(box, place(0, 2.1, -0.02), [2.3, 0.05, 1.12], awning, slope);
      for (let n = 0; n < 5; n++) add(box, place(-0.92 + n * 0.46, 1.8, 0.58), [0.4, 0.16, 0.04], n % 2 ? awning : [awning[0] * 1.5, awning[1] * 1.5, awning[2] * 1.5]);
      for (let n = 0; n < 6; n++) {
        const a = -0.75 + (n % 3) * 0.75;
        const f = n < 3 ? 0.18 : -0.2;
        const goods = PRODUCE[(n + k) % PRODUCE.length]!;
        add(box, place(a, 0.98, f), [0.42, 0.16, 0.3], CRATE);
        add(box, place(a, 1.07, f), [0.36, 0.05, 0.25], goods);
      }
      stalls[k] = { parts, up: false };
    },

    /** Puts a stall up, or takes it down. */
    showStall(k: number, up: boolean) {
      const stall = stalls[k];
      if (!stall || stall.up === up) return;
      stall.up = up;
      for (const { id, size } of stall.parts) scale.set(id, ...(up ? size : ([0, 0, 0] as V3)));
    },

    /**
     * Dresses a common building once it stands: the well's windlass, rope and bucket; a boat on
     * trestles in the boat shed and fish drying on racks before it; a log on trestles over the
     * sawpit, its saw and a stack of boards; the smithy's anvil on a stump, its quench tub and
     * bellows; sacks by the granary's step; offerings on the shrine's plinth.
     */
    civic(planned: Planned, groundAt: (x: number, z: number) => number) {
      const { plot, floor, kind } = planned;
      const world = (u: number, y: number, v: number): V3 => {
        const [x, z] = cellOf(plot, u, v);
        return [x + 0.5, y, z + 0.5];
      };
      const [o, a] = [cellOf(plot, 0, 0), cellOf(plot, 1, 0)];
      const square = quat.fromAxisAngle(UP, Math.atan2(-(a[1] - o[1]), a[0] - o[0]), quat.create());
      const piece = (position: V3, size: V3, color: V3, mesh = box, rotation: ArrayLike<number> = square) => set.add(mesh, { position, rotation: Array.from(rotation), scale: size, color, roughness: 0.85 });
      /** A beam between two local points, `u, y, v` each. */
      const span = (from: V3, to: V3, w: number, color: V3, mesh = box) => beam(world(...from), world(...to), w, w, color, mesh);
      const groundUnder = (u: number, v: number) => groundAt(...cellOf(plot, Math.floor(u + 0.5), Math.floor(v + 0.5)));
      if (kind === 'well') {
        span([-0.2, floor + 2.45, 1], [2.2, floor + 2.45, 1], 0.32, BARK, box);
        span([2.25, floor + 2.45, 1], [2.25, floor + 2.1, 1.25], 0.07, WEATHERED);
        span([1, floor + 2.3, 1], [1, floor + 0.4, 1], 0.03, STRAW);
        piece(world(1, floor + 0.25, 1), [0.3, 0.32, 0.3], WEATHERED, box);
        piece(world(0.15, floor + 1.18, 0.1), [0.34, 0.34, 0.34], WOOD, box);
      } else if (kind === 'boatshed') {
        // The boat bottom up on two trestles, bow to the water, with oars along its side
        for (const v of [1.8, 4.6]) {
          span([1.2, floor + 0.55, v], [2.8, floor + 0.55, v], 0.14, WEATHERED);
          for (const u of [1.3, 2.7]) span([u, floor, v], [u, floor + 0.55, v], 0.1, WEATHERED);
        }
        // Tarred and upturned: the gunwale on the trestles, the bilge rounding up to the keel
        const hull: V3 = [0.09, 0.075, 0.065];
        piece(world(2, floor + 0.64, 3.3), [1.44, 0.08, 3.5], [0.2, 0.14, 0.09]);
        piece(world(2, floor + 0.88, 3.3), [1.3, 0.4, 3.4], hull);
        piece(world(2, floor + 1.14, 3.3), [0.8, 0.14, 3.2], hull);
        piece(world(2, floor + 1.24, 3.3), [0.12, 0.08, 3.9], [0.22, 0.15, 0.09]);
        const pointed = quat.multiply(square, quat.fromAxisAngle(UP, Math.PI / 4, quat.create()), quat.create());
        for (const v of [1.25, 5.35]) piece(world(2, floor + 0.9, v), [0.9, 0.36, 0.9], hull, box, pointed);
        for (const u of [0.75, 3.25]) span([u, floor + 0.2, 1.5], [u, floor + 0.2, 5.2], 0.07, WOOD);
        // Two racks of split fish before it, on the water side
        for (const [u, v] of [[-1.6, -1.2], [-1.6, -3.4]] as const) {
          const y = groundUnder(u, v);
          for (const s of [-1, 1]) {
            span([u + s * 0.9 - 0.3, y, v], [u + s * 0.9, y + 1.5, v], 0.07, WEATHERED);
            span([u + s * 0.9 + 0.3, y, v], [u + s * 0.9, y + 1.5, v], 0.07, WEATHERED);
          }
          span([u - 1.05, y + 1.45, v], [u + 1.05, y + 1.45, v], 0.06, WEATHERED);
          for (let n = 0; n < 6; n++) piece(world(u - 0.7 + n * 0.28, y + 1.18, v), [0.12, 0.48, 0.04], n % 2 ? [0.42, 0.42, 0.4] : [0.36, 0.3, 0.24]);
        }
      } else if (kind === 'sawpit') {
        for (const v of [1.3, 3.7]) {
          span([0.1, floor + 0.4, v], [1.9, floor + 0.4, v], 0.16, WEATHERED);
          for (const u of [0.1, 1.9]) span([u, floor, v], [u, floor + 0.4, v], 0.12, WEATHERED);
        }
        span([1, floor + 0.78, 0.6], [1, floor + 0.78, 4.4], 0.6, BARK, box);
        piece(world(1, floor + 0.7, 2.6), [0.04, 2.9, 0.16], [0.3, 0.3, 0.32]);
        piece(world(1, floor + 2.12, 2.6), [0.5, 0.06, 0.06], WOOD);
        for (let n = 0; n < 6; n++) piece(world(3.2, floor + 0.06 + n * 0.11, 2.5), [0.62, 0.1, 3.2 - (n % 2) * 0.2], n % 2 ? WOOD : WEATHERED);
      } else if (kind === 'smithy') {
        piece(world(1.6, floor + 0.3, 1.6), [0.5, 0.6, 0.5], BARK, box);
        piece(world(1.6, floor + 0.72, 1.6), [0.55, 0.24, 0.28], [0.1, 0.1, 0.11]);
        piece(world(1.95, floor + 0.76, 1.6), [0.2, 0.12, 0.14], [0.1, 0.1, 0.11]);
        piece(world(3.3, floor + 0.28, 1.4), [0.56, 0.56, 0.56], WEATHERED, box);
        piece(world(3.3, floor + 0.55, 1.4), [0.48, 0.03, 0.48], [0.04, 0.05, 0.06], box);
        piece(world(3.35, floor + 0.55, 2.7), [0.5, 0.3, 0.9], [0.2, 0.14, 0.09]);
      } else if (kind === 'granary') {
        for (const [u, v] of [[2.4, -0.9], [2.85, -0.9], [2.6, -0.95]] as const) piece(world(u, groundUnder(u, v) + 0.27, v), [0.4, 0.54, 0.34], [0.34, 0.28, 0.17], box);
      } else if (kind === 'shrine') {
        for (const [u, color] of [[0.25, [0.36, 0.1, 0.06]], [0.6, [0.38, 0.32, 0.08]], [1.75, [0.3, 0.26, 0.18]]] as const) piece(world(u, floor + 1.07, 1), [0.18, 0.14, 0.18], color as V3);
      }
    },

    /** Opens a house's shutters, its windows lit after dark, or closes them, dark. */
    light(house: House, open: boolean) {
      const kept = shutters.get(house);
      if (!kept || kept.open === open) return;
      kept.open = open;
      for (const leaf of kept.leaves) set.fields.position.set(leaf.id, ...(open ? leaf.open : leaf.closed));
    },

    /** Lights a fire on the hearth's coals: three flickering tongues, a few logs, and its glow from afar. */
    fire(at: readonly number[]) {
      const [x, y, z] = at as V3;
      for (let n = 0; n < 4; n++) {
        const a = (n / 4) * Math.PI;
        beam([x - Math.cos(a) * 0.55, y + 0.12, z - Math.sin(a) * 0.55], [x + Math.cos(a) * 0.55, y + 0.12, z + Math.sin(a) * 0.55], 0.16, 0.16, BARK, box);
      }
      FLAMES.forEach((heat, n) => {
        const size: V3 = [0.3 - n * 0.06, 0.6 - n * 0.12, 0.3 - n * 0.06];
        fire.push({ id: set.add(box, { position: [x, y + 0.4, z], scale: size, color: [1, 0.6, 0.2], emission: heat }), size, heat, phase: n * 2.1 });
      });
      const glowAt: V3 = [x, y + 0.6, z];
      glows.set('hearth', [{ id: set.add(box, { position: glowAt, scale: 0, color: [0.02, 0.02, 0.02], emission: HEARTH_GLOW }), at: glowAt, size: 0, growth: HEARTH_GROWTH, least: 0.5, light: HEARTH_GLOW, dusk: false, lit: 1 }]);
    },

    /**
     * Gives a lived-in house its stand-in for past the volume's hand-over: a box of its walls, a
     * slab for its eaves and a gable over the steps of its roof, the ridge running front to back;
     * and a pane for each window.
     */
    house(house: House) {
      const { plot, floor } = house;
      const [u0x, u0z] = cellOf(plot, 0, 0);
      const [u1x, u1z] = cellOf(plot, 1, 0);
      const yaw = Math.atan2(-(u1z - u0z), u1x - u0x);
      const turned = quat.fromAxisAngle(UP, yaw, quat.create()) as Q;
      // Its walls' colour as they read from afar: daub between plank posts and beams, or its material
      const timber = mixOf([colorOf(Kind.daub), 0.6], [colorOf(Kind.plank), 0.4]);
      const colourOf = (kind: number) => (kind === Kind.daub ? timber : colorOf(kind));
      // The plan's boxes, a gable's sides sloping at its roof's pitch
      // A ridge across the front turns its gable a quarter
      const crosswise = quat.fromAxisAngle(UP, yaw + Math.PI / 2, quat.create()) as Q;
      const ids = house.proxy.map((part) =>
        outer.add(part.shape === 'gable' ? roofed : box, { position: part.shape === 'gable' ? [part.at[0], part.at[1] + 0.75, part.at[2]] : part.at, rotation: [...(part.across ? crosswise : turned)], scale: 0, color: colourOf(part.kind), roughness: 0.9 }),
      );
      const sizes: V3[] = house.proxy.map((part) =>
        part.shape === 'gable' ? (part.across ? [part.size[2] + 1, part.size[1] + 0.5, part.size[0]] : [part.size[0] + 1, part.size[1] + 0.5, part.size[2]]) : [part.size[0] + PROUD * 2, part.size[1], part.size[2] + PROUD * 2],
      );
      standIns.set(house, { ids, sizes, shown: false });
      shutter(house, house.windows, true);
      // Its door's leaf, shut in the doorway against the inner face of the wall
      const [wx, wz] = cellOf(plot, plot.door, 0);
      const [ox, oz] = [house.door[0] - 0.5 - wx, house.door[2] - 0.5 - wz];
      const [ax, az] = [u1x - u0x, u1z - u0z];
      const hinge: V3 = [wx + 0.5 - ax * 0.45 - ox * 0.38, floor + 0.97, wz + 0.5 - az * 0.45 - oz * 0.38];
      const id = set.add(box, { position: hinge, scale: [0.9, 1.94, 0.08], color: WOOD, roughness: 0.85 });
      doors.set(house, { id, hinge, across: [ax, az], out: [ox, oz], angle: -1 });
      swing(house, 0);
      panes.set(
        house,
        // With the night looks only the household's lit rooms show, each at its own warmth
        house.windows.flatMap((window) => {
          const light = windowLight(house, window, WINDOW_GLOW, 1);
          if (!light.some((v) => v > 0)) return [];
          // Past the hand-over level 0's ring stands each column to its top, so an eave's overhang walls
          // in the panes under it; with the night looks they stand out past it
          const out = nightLook() ? EAVE_CLEAR : 0;
          const at: V3 = [window.at[0] + window.out[0] * out, window.at[1], window.at[2] + window.out[1] * out];
          return [{ id: outer.add(box, { position: at, rotation: [...quat.fromAxisAngle(UP, Math.atan2(window.out[0], window.out[1]), spin)], scale: 0, color: [0.02, 0.02, 0.02], emission: light }), at, size: 0, growth: GLOW_GROWTH, least: GLOW_LEAST, light, dusk: true, lit: 1 }];
        }),
      );
    },

    swing,

    /** Closes shutters over a house's windows that stay while it is built on, so none shows a light; the last ones go first. */
    shut(house: House, windows: House['windows']) {
      for (const leaf of shutters.get(house)?.leaves ?? []) set.remove(leaf.id);
      shutters.delete(house);
      if (windows.length) shutter(house, windows, false);
    },

    /** Takes a house's stand-in, glows, shutters and door away, as when it is built on. */
    drop(house: House) {
      for (const leaf of shutters.get(house)?.leaves ?? []) set.remove(leaf.id);
      shutters.delete(house);
      const door = doors.get(house);
      if (door) set.remove(door.id);
      doors.delete(house);
      for (const id of standIns.get(house)?.ids ?? []) outer.remove(id);
      for (const pane of panes.get(house) ?? []) outer.remove(pane.id as never);
      standIns.delete(house);
      panes.delete(house);
    },

    /**
     * Flickers the fire, shows the stand-ins, their window panes, dark by day and as lit as `dusk`
     * says, and the hearth's glow from afar; with `far` off, none of them.
     */
    update(time: number, dusk: number, eye: readonly number[], far = true) {
      for (const flame of fire) {
        const flicker = 0.75 + 0.25 * Math.sin(time * 11 + flame.phase) * Math.sin(time * 7.3 + flame.phase * 1.7);
        scale.set(flame.id, flame.size[0], flame.size[1] * flicker, flame.size[2]);
        emission.set(flame.id, flame.heat[0] * flicker, flame.heat[1] * flicker, flame.heat[2] * flicker);
      }
      for (const standIn of standIns.values()) {
        if (far === standIn.shown) continue;
        standIn.shown = far;
        standIn.ids.forEach((id, n) => (far ? outer.fields.scale.set(id, ...standIn.sizes[n]!) : outer.fields.scale.set(id, 0, 0, 0)));
      }
      for (const glow of glows.get('hearth') ?? []) showGlow(glow, eye, far, scale, GLOWS_FROM);
      const shading = Math.round(dusk * 32) / 32;
      for (const [house, list] of panes) {
        const shut = shutters.get(house)?.open === false;
        for (const pane of list) {
          const lit = shut ? 0 : shading * levelAt(pane.at, eye);
          showGlow(pane, eye, far && lit > 0, outer.fields.scale);
          if (pane.size > 0 && lit !== pane.lit) {
            outer.fields.emission.set(pane.id as never, pane.light[0] * lit, pane.light[1] * lit, pane.light[2] * lit);
            pane.lit = lit;
          }
        }
      }
      frames.write(frame++);
      set.flush();
      crops.flush();
      outer.flush();
    },

    /** How many rows the set holds, for shots. */
    get rows() {
      return set.count;
    },

    destroy() {
      set.destroy();
      crops.destroy();
      pool.destroy();
    },
  };
}
