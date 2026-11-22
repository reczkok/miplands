import { sequence, smoothNoise } from './blasts.ts';
import { Mode, type Shape } from './blocks.ts';
import { Kind } from './cells.ts';
import { boxShape, columnKey, mark } from './houses.ts';

/**
 * The tarn toy's stage, in canyon country: a red-rock tier at 269 and the bench 29 under it, the
 * slope between them shaped as a natural fall, broken by outcrops and cut by three gullies. On the tier's edge a perched mountain lake stands
 * over the land in a hollow, held by its rim alone, the rim higher on the far side. A bay runs
 * east from it along the edge, narrowing over a stone shelf, the ford, then widening to its end,
 * where the rim dips to a saddle over a dry wash. A gully falls from the near rim down the slope
 * to beside the town, so water let through the rim there runs down to it.
 */
export const STAGE = {
  tier: 269,
  bench: 240,
  /** The still water's level: its first air cell, four over the tier. */
  water: 273,
  /** How high the store stands over `water` when staged, under the saddle. */
  rise: 0.6,
  /** The lake's middle and its mean radius, give or take `wobble`. */
  lake: { x: 4244, z: 7900, radius: 30, wobble: 6 },
  /** The bay: from where it leaves the lake to its end, its middle line's z. */
  bay: { x0: 4262, x1: 4337, z: 7912 },
  /** The stone shelf across the bay's neck, a cell under the water: the ford once the bay is drained. */
  shelf: { x0: 4286, x1: 4295 },
  /** The rim's low saddle at the bay's end, a cell lower than the rest: where a swollen tarn spills unless a cut is lower. */
  saddle: { x: 4339, z: 7913, reach: 2.5 },
  /** The gully from the near rim's foot down to beside the town, and the dry wash from the saddle to the bench's east cliff. */
  gully: [
    [4235, 7930],
    [4236, 7938],
    [4231, 7954],
    [4237, 7971],
    [4233, 7987],
    [4237, 8001],
  ],
  wash: [
    [4343, 7915],
    [4350, 7931],
    [4355, 7950],
    [4361, 7990],
    [4400, 8010],
    [4470, 8030],
    [4548, 8044],
  ],
  /** A dry ravine down the slope west of the lake, and the square of country the stage shapes. */
  ravine: [
    [4186, 7934],
    [4191, 7955],
    [4183, 7976],
    [4189, 7998],
    [4184, 8018],
  ],
  country: { x0: 4120, x1: 4460, z0: 7830, z1: 8070 },
  /** The town's hearth on the bench, under the tarn. */
  hearth: { x: 4282, z: 8008 },
  /** The first monument, on the tier west of the lake, over the town. */
  monument: [4176, 7928] as const,
  /** Where the quarry is cut: on the tier between the lake and the bay's end, across the water from the town. */
  quarry: { x: 4312, z: 7890 },
  /** Where the player starts: by the hearth, facing over the town up at the tarn. */
  spawn: { position: [4282.5, 244, 8013.5], yaw: 0, pitch: 0.12 },
  /** Where the volume is held while the stage is laid: it holds the lake, the bay's end and the spawn at once. */
  hold: [4272, 269, 7952] as const,
} as const;

/** The stage as laid: each column's new ground, the water's beds, the rim, and what to stamp. */
export interface Layout {
  /** Each column the stage changes: its ground once stamped. */
  grounds: Map<number, { x: number; z: number; ground: number }>;
  /** The lake's and bay's columns, the water's, by key. */
  water: Set<number>;
  /** The bay's columns. */
  bay: Set<number>;
  /** The shelf's columns. */
  shelf: Set<number>;
  /** The rim's columns, round the water. */
  rim: Set<number>;
  /** The ford's ends, on the banks either side of the shelf. */
  ford: { from: [number, number]; to: [number, number] };
  /** What to stamp, in order. */
  shapes: Shape[];
}

const smooth = (t: number) => t * t * (3 - 2 * t);
const clamp01 = (t: number) => Math.min(1, Math.max(0, t));
const NEIGHBOURS = [
  [1, 0],
  [-1, 0],
  [0, 1],
  [0, -1],
] as const;

/**
 * Lays the stage over the land as generated: the slope's fall, the lake's hollow and rim, the bay
 * and its shelf, the gully, the wash and the ravine. Returns each changed column's ground and the shapes.
 */
export function layOut(natural: (x: number, z: number) => number): Layout {
  const { water: W, tier, bench } = STAGE;
  const grounds = new Map<number, { x: number; z: number; ground: number }>();
  const groundOf = (x: number, z: number) => grounds.get(columnKey(x, z))?.ground ?? natural(x, z);
  const set = (x: number, z: number, ground: number) => grounds.set(columnKey(x, z), { x, z, ground });

  // The stage's country: the tier, the slope and the bench, in gentle relief, its edges fading
  // into the land round it. The slope's top and foot bend by tens of cells along it and its
  // contours wander, so its bands never run straight; it is steepest in its middle
  const { country } = STAGE;
  const fade = (x: number, z: number) => smooth(clamp01(Math.min(x - country.x0, country.x1 - 1 - x, z - country.z0, country.z1 - 1 - z) / 24));
  /** 1 well inside a stretch of x, easing to 0 over its last 20 cells. */
  const within = (x: number, x0: number, x1: number) => smooth(clamp01(Math.min(x - x0, x1 - x) / 20));
  const topAt = (x: number) => {
    const top = 7950 + 22 * smoothNoise(x, 0, 70, 12) + 7 * smoothNoise(x, 0, 23, 15);
    // Clear of the rim under the lake and its bay
    return top + (Math.max(top, 7942 + 9 * Math.abs(smoothNoise(x, 0, 29, 19))) - top) * within(x, 4180, 4372);
  };
  const footAt = (x: number) => {
    const foot = topAt(x) + 52 + 10 * smoothNoise(x, 0, 41, 13);
    // Short of the hearth over the town
    return foot + (Math.min(foot, 7999 - 6 * Math.abs(smoothNoise(x, 0, 31, 20))) - foot) * within(x, 4202, 4362);
  };
  for (let z = country.z0; z < country.z1; z++) {
    for (let x = country.x0; x < country.x1; x++) {
      const was = natural(x, z);
      if (!(was > bench - 4 && was < tier + 3)) continue;
      const [top, foot] = [topAt(x), footAt(x)];
      const t = clamp01((z + 4 * smoothNoise(x, z, 24, 16) - top) / (foot - top));
      const relief = 1.3 * smoothNoise(x, z, 31, 17) + 0.7 * smoothNoise(x, z, 12, 18);
      const shaped = tier - (tier - bench) * smooth(t) + relief + 2 * Math.sin(Math.PI * t) * smoothNoise(x, z, 11, 11);
      const ground = Math.round(was + (shaped - was) * fade(x, z));
      if (ground !== was) set(x, z, ground);
    }
  }
  // Outcrops of rock standing out of the fall, breaking its bands, clear of the gully and the way up
  const random = sequence(0x7a2e);
  for (let n = 0, made = 0; n < 40 && made < 9; n++) {
    const cx = 4140 + random() * 300;
    const cz = topAt(cx) + 6 + random() * 36;
    const [rx, rz, lift] = [4 + random() * 6, 2 + random() * 2.5, 3 + Math.floor(random() * 3)];
    if ([4186, 4236, 4258, 4355].some((clear) => Math.abs(cx - clear) < rx + 7)) continue;
    made++;
    const ledge = groundOf(Math.floor(cx), Math.floor(cz)) + lift;
    for (let z = Math.floor(cz - rz); z <= cz + rz; z++) {
      for (let x = Math.floor(cx - rx); x <= cx + rx; x++) {
        const e = ((x + 0.5 - cx) / rx) ** 2 + ((z + 0.5 - cz) / rz) ** 2;
        // Its top falls with the slope behind it, a cell for each two out
        if (e < 1) set(x, z, Math.max(groundOf(x, z), ledge - Math.floor(Math.max(0, z - cz) / 2)));
      }
    }
  }

  // The water: the lake's ragged round and the bay's band, narrowing to its neck over the shelf
  const { lake, bay, shelf, saddle } = STAGE;
  const radiusAt = (angle: number) => lake.radius + lake.wobble * smoothNoise(Math.cos(angle) * 2.2 + 5, Math.sin(angle) * 2.2 + 5, 1, 21);
  const halfAt = (x: number) => {
    const neck = 4.5;
    const wide = 9.5;
    let half: number;
    if (x < 4268) half = 9;
    else if (x < 4284) half = 9 + ((neck - 9) * (x - 4268)) / 16;
    else if (x < 4297) half = neck;
    else if (x < 4313) half = neck + ((wide - neck) * (x - 4297)) / 16;
    else if (x < 4327) half = wide;
    else half = wide * Math.sqrt(Math.max(0, 1 - ((x - 4327) / (bay.x1 - 4327)) ** 2));
    return half + 0.8 * smoothNoise(x, 3, 14, 22);
  };
  const water = new Set<number>();
  const bays = new Set<number>();
  const shelves = new Set<number>();
  const cells: [number, number][] = [];
  for (let z = lake.z - 45; z < lake.z + 45; z++) {
    for (let x = lake.x - 45; x < bay.x1 + 2; x++) {
      const [dx, dz] = [x + 0.5 - lake.x, z + 0.5 - lake.z];
      const inLake = Math.hypot(dx, dz) < radiusAt(Math.atan2(dz, dx)) && z < 7933;
      const inBay = x >= bay.x0 && x < bay.x1 && Math.abs(z + 0.5 - bay.z - 2.5 * smoothNoise(x, 40, 14, 22)) < halfAt(x);
      if (!inLake && !inBay) continue;
      water.add(columnKey(x, z));
      cells.push([x, z]);
      if (inBay && !inLake) bays.add(columnKey(x, z));
      if (inBay && !inLake && x >= shelf.x0 && x < shelf.x1) shelves.add(columnKey(x, z));
    }
  }
  // Each water column's steps in from the shore, and each land column's steps out to it
  const steps = new Map<number, number>();
  const spread = (from: [number, number][], inside: boolean, most: number) => {
    let front = from;
    for (let step = 1; front.length && step <= most; step++) {
      const next: [number, number][] = [];
      for (const [x, z] of front) {
        for (const [dx, dz] of NEIGHBOURS) {
          const [nx, nz] = [x + dx, z + dz];
          const key = columnKey(nx, nz);
          if (water.has(key) !== inside || steps.has(key)) continue;
          steps.set(key, step);
          next.push([nx, nz]);
        }
      }
      front = next;
    }
  };
  const shore = cells.filter(([x, z]) => NEIGHBOURS.some(([dx, dz]) => !water.has(columnKey(x + dx, z + dz))));
  for (const [x, z] of shore) steps.set(columnKey(x, z), 1);
  spread(shore, true, 40);
  for (const [x, z] of cells) {
    const key = columnKey(x, z);
    const s = steps.get(key) ?? 1;
    const deep = shelves.has(key) ? 1 : bays.has(key) ? Math.min(1 + 0.8 * s, 3.5) : Math.min(1 + 0.7 * s, 8 + 1.5 * smoothNoise(x, z, 8, 23));
    set(x, z, Math.round(W - deep));
  }
  // The rim: a crest two over the water a cell or two out, falling away to the land, higher to the
  // north on the far side, and a cell lower at the saddle
  const outside = new Map<number, { x: number; z: number; d: number }>();
  {
    let front = shore;
    const seen = new Set<number>(water);
    for (let step = 1; front.length && step <= 16; step++) {
      const next: [number, number][] = [];
      for (const [x, z] of front) {
        for (const [dx, dz] of NEIGHBOURS) {
          const [nx, nz] = [x + dx, z + dz];
          const key = columnKey(nx, nz);
          if (seen.has(key)) continue;
          seen.add(key);
          outside.set(key, { x: nx, z: nz, d: step });
          next.push([nx, nz]);
        }
      }
      front = next;
    }
  }
  const rim = new Set<number>();
  for (const [key, { x, z, d }] of outside) {
    const far = smooth(clamp01((7904 - z) / 26));
    const low = Math.hypot(x + 0.5 - saddle.x, z + 0.5 - saddle.z) < saddle.reach;
    const crest = low ? W + 1 : W + 2 + Math.round(far * (5 + 3 * smoothNoise(x, z, 10, 24)));
    const k = far > 0.3 ? 0.75 : 1;
    const height = Math.round(d <= 2 ? crest : crest - (d - 2) * k * (1 + 0.15 * smoothNoise(x, z, 7, 25)));
    const was = groundOf(x, z);
    if (d <= 2 || height > was) {
      set(x, z, Math.max(was, height));
      if (d <= 2) rim.add(key);
    }
  }

  // The gully from under the near rim to beside the town, and the wash from the saddle: each a bed
  // falling all the way, banks sloping up from it, sand under it
  const beds = new Map<number, { x: number; z: number; bed: number }>();
  const channel = (points: readonly (readonly [number, number])[], deep: number, wide: number, seed: number) => {
      let bed = Infinity;
    for (let n = 1; n < points.length; n++) {
      const [[ax, az], [bx, bz]] = [points[n - 1]!, points[n]!];
      const count = Math.ceil(Math.hypot(bx - ax, bz - az) * 2);
      for (let k = 0; k <= count; k++) {
        const t = k / count;
        const [x, z] = [ax + (bx - ax) * t + smoothNoise(ax + bx * t, az, 6, seed) * 1.2, az + (bz - az) * t];
        bed = Math.min(bed, Math.floor(groundOf(Math.floor(x), Math.floor(z)) - deep));
        for (let dz = -4; dz <= 4; dz++) {
          for (let dx = -4; dx <= 4; dx++) {
            const off = Math.hypot(dx, dz);
            if (off > wide) continue;
            const [cx, cz] = [Math.floor(x + dx), Math.floor(z + dz)];
            const floor = bed + Math.max(0, Math.round(off - wide * 0.45));
            const key = columnKey(cx, cz);
            const had = beds.get(key);
            if (!had || floor < had.bed) beds.set(key, { x: cx, z: cz, bed: floor });
          }
        }
      }
    }
  };
  channel(STAGE.gully, 2.5, 3.2, 31);
  channel(STAGE.wash, 2, 3, 32);
  channel(STAGE.ravine, 2, 2.6, 33);
  // The channels run up to the rim's foot and never through it
  for (const [key, { x, z, bed }] of beds) if (bed < groundOf(x, z) && !rim.has(key) && !water.has(key)) set(x, z, bed);

  // The shapes: rock where the land rises, air where it falls, stone for the shelf, sand in the beds
  const all = [...grounds.values()];
  const [x0, z0] = [Math.min(...all.map((c) => c.x)), Math.min(...all.map((c) => c.z))];
  const [x1, z1] = [Math.max(...all.map((c) => c.x)) + 1, Math.max(...all.map((c) => c.z)) + 1];
  const y0 = Math.min(...all.map((c) => Math.min(c.ground, natural(c.x, c.z)))) - 2;
  const y1 = Math.max(...all.map((c) => Math.max(c.ground, natural(c.x, c.z)))) + 4;
  const box = (kind: number, mode: number) => boxShape([x0, y0, z0], [x1 - x0, y1 - y0, z1 - z0], kind, mode);
  const [air, rock, stone, sand] = [box(Kind.air, Mode.all), box(Kind.clay, Mode.all), box(Kind.stone, Mode.all), box(Kind.sand, Mode.all)];
  for (const { x, z, ground } of all) {
    const was = natural(x, z);
    for (let y = ground; y < was + 4; y++) mark(air, x, y, z);
    for (let y = was; y < ground; y++) mark(rock, x, y, z);
    const key = columnKey(x, z);
    if (shelves.has(key)) mark(stone, x, ground - 1, z);
    else if (beds.has(key) && !water.has(key)) mark(sand, x, ground - 1, z);
  }
  // The ford's ends: across the neck at the shelf's middle, past the rim on either bank
  const fx = Math.floor((shelf.x0 + shelf.x1) / 2);
  const neck = cells.filter(([x]) => x === fx).map(([, z]) => z);
  return {
    grounds,
    water,
    bay: bays,
    shelf: shelves,
    rim,
    ford: { from: [fx, Math.min(...neck) - 5], to: [fx, Math.max(...neck) + 5] },
    shapes: [air, rock, stone, sand],
  };
}
