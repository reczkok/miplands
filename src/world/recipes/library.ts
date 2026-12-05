import { d } from 'typegpu';
import { add, type Built, endInside, firstInside, type V3 } from './builder.ts';
import { rowOf } from './carrying.ts';
import { palm } from './palm.ts';
import { Cluster, DENTED, FULL, LAYER_REACHES, LEAFY, MAX_TREES, Run, Template, TEMPLATES, WOODEN } from './schema.ts';
import {
  canopy,
  CANOPY_FORMS,
  giant,
  GIANT_SEEDS,
  GIANT_SIZES,
  grow,
  oak,
  OAK_SEEDS,
  OAK_SIZES,
  PALM_LEANS,
  PALM_SEEDS,
  type Planted,
  spire,
  SPIRE_SEEDS,
  SPIRE_SIZES,
} from './species.ts';

/**
 * The template library: every recipe built once into its bounds, crown, clearing and stamp, then
 * into the rows of the table the GPU reads, a template at a time so a page can take a frame between.
 */

/** A template as the CPU builds it: its recipe, its bounds, crown and clearing, and its stamp. */
interface Shaped {
  built: Built;
  low: V3;
  high: V3;
  crown: [number, number];
  clear: number;
  stamp: Uint32Array;
}

/** Bounds, crown, clearing and stamp of a built recipe. */
const templateOf = (built: Built): Shaped => {
  const low: V3 = [Infinity, Infinity, Infinity];
  const high: V3 = [-Infinity, -Infinity, -Infinity];
  const span = (a: V3, b: V3) => {
    for (let k = 0; k < 3; k++) {
      low[k] = Math.min(low[k]!, Math.floor(a[k]!));
      high[k] = Math.max(high[k]!, Math.ceil(b[k]!));
    }
  };
  for (const run of built.runs) span(run.low, run.high);
  let [crownLow, crownHigh] = [Infinity, -Infinity];
  for (const cluster of built.clusters) {
    const reach = cluster.box ? cluster.half : (cluster.half.map((h) => h * 1.15) as V3);
    span(add(cluster.centre, reach.map((v) => -v) as V3), add(cluster.centre, reach));
    crownLow = Math.min(crownLow, Math.floor(cluster.centre[1] - cluster.half[1]));
    crownHigh = Math.max(crownHigh, Math.ceil(cluster.centre[1] + cluster.half[1]));
  }
  const clear = Math.max(-low[0], high[0], -low[2], high[2]) + 3;
  // The cells as `kindIn` reads them, x fastest, then z, then y: wood over leaves, a leaf held
  // whole over one the dents may take
  const size = [high[0] - low[0], high[1] - low[1], high[2] - low[2]];
  const codes = new Uint8Array(size[0]! * size[1]! * size[2]!);
  const fill = (a: V3, b: V3, code: number) => {
    // The cells whose middles lie strictly inside the box
    const first = a.map(firstInside);
    const end = b.map(endInside);
    for (let y = Math.max(first[1]!, low[1]); y < Math.min(end[1]!, high[1]); y++) {
      for (let z = Math.max(first[2]!, low[2]); z < Math.min(end[2]!, high[2]); z++) {
        for (let x = Math.max(first[0]!, low[0]); x < Math.min(end[0]!, high[0]); x++) {
          const at = x - low[0] + size[0]! * (z - low[2] + size[2]! * (y - low[1]));
          const had = codes[at]!;
          if (had === WOODEN || had === code || (had === LEAFY && code === DENTED)) continue;
          codes[at] = code;
        }
      }
    }
  };
  for (const run of built.runs) if (run.radius >= FULL) fill(run.low, run.high, WOODEN);
  for (const cluster of built.clusters) {
    if (cluster.box) {
      fill(add(cluster.centre, cluster.half.map((v) => -v) as V3), add(cluster.centre, cluster.half), LEAFY);
      continue;
    }
    for (const [x, y, z] of LAYER_REACHES) {
      const reach: V3 = [cluster.half[0] * x, cluster.half[1] * y, cluster.half[2] * z];
      const [a, b] = [add(cluster.centre, reach.map((v) => -v) as V3), add(cluster.centre, reach)];
      fill(a.map((v) => v + 1) as V3, b.map((v) => v - 1) as V3, LEAFY);
      fill(a, b, DENTED);
    }
  }
  // Wood keeps the leaves round it: a blob's outer cells beside wood take no dents, and a limb's
  // end that reaches its crown grows leaves on its open sides, so no tip pokes out of its mass
  const cellAt = (x: number, y: number, z: number) =>
    x < 0 || y < 0 || z < 0 || x >= size[0]! || y >= size[1]! || z >= size[2]! ? -1 : x + size[0]! * (z + size[2]! * y);
  const SIDES = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]] as const;
  const leafCode = (code: number) => code === LEAFY || code === DENTED;
  const covered: number[] = [];
  for (let y = 0; y < size[1]!; y++) {
    for (let z = 0; z < size[2]!; z++) {
      for (let x = 0; x < size[0]!; x++) {
        if (codes[cellAt(x, y, z)] !== WOODEN) continue;
        let wood = 0;
        let crowned = false;
        for (let dy = -1; dy <= 1; dy++) {
          for (let dz = -1; dz <= 1; dz++) {
            for (let dx = -1; dx <= 1; dx++) {
              const at = cellAt(x + dx, y + dy, z + dz);
              if (at < 0 || (dx === 0 && dy === 0 && dz === 0)) continue;
              if (codes[at] === WOODEN) wood++;
              else if (leafCode(codes[at]!)) crowned = true;
            }
          }
        }
        for (const [dx, dy, dz] of SIDES) {
          const at = cellAt(x + dx, y + dy, z + dz);
          if (at < 0) continue;
          if (codes[at] === DENTED || (codes[at] === 0 && crowned && wood <= 1)) covered.push(at);
        }
      }
    }
  }
  for (const at of covered) codes[at] = LEAFY;
  const stamp = new Uint32Array(Math.ceil(codes.length / 16));
  for (let n = 0; n < codes.length; n++) stamp[n >>> 4]! |= codes[n]! << ((n & 15) * 2);
  return { built, low, high, crown: [crownLow, crownHigh], clear, stamp };
};

/**
 * The template library: the bench's trees by row index, then the world's oaks, canopy trees,
 * giants and palms. `OAKS` is the first world template.
 */
export const libraryOf = (planted: readonly Planted[]) => {
  const templates = planted.slice(0, MAX_TREES).map((tree) => templateOf(grow(tree)));
  const OAKS = templates.length;
  for (const [bucket, size] of OAK_SIZES.entries()) {
    for (let n = 0; n < OAK_SEEDS; n++) templates.push(templateOf(oak(0x5a0 + bucket * 0x101 + n * 0x9e3, size, 0)));
  }
  for (const [bucket, size] of GIANT_SIZES.entries()) {
    // The canopy's small trees under the giants in all their forms, then the giants
    for (let n = 0; n < GIANT_SEEDS; n++) templates.push(templateOf(size < 0.7 ? canopy(0x7b1 + bucket * 0x10 + n * 0x131, size / 0.4, CANOPY_FORMS[n]!) : giant(0x7b1 + bucket * 0x10 + n * 0x131, size)));
  }
  for (const [bucket, lean] of PALM_LEANS.entries()) {
    for (let n = 0; n < PALM_SEEDS; n++) templates.push(templateOf(palm(0x3c5 + bucket * 0x17 + n * 0x2b9, 0, lean)));
  }
  for (const [bucket, size] of SPIRE_SIZES.entries()) {
    for (let n = 0; n < SPIRE_SEEDS; n++) templates.push(templateOf(spire(0x6d3 + bucket * 0x29 + n * 0x1f7, size)));
  }
  if (templates.length > TEMPLATES) throw new Error(`A tree's word names ${TEMPLATES} templates, not the library's ${templates.length}.`);
  return { templates, OAKS };
};

/**
 * The template library's rows as the table holds them, built a template at a time: it yields the
 * share built after each, so a page can take a frame between, and returns the rows.
 */
export function* rowsOf(planted: readonly Planted[] = []) {
  const { templates, OAKS } = libraryOf(planted);
  const templateRows: d.Infer<typeof Template>[] = [];
  const runRows: d.Infer<typeof Run>[] = [];
  const clusterRows: d.Infer<typeof Cluster>[] = [];
  const stamps: number[] = [];
  for (const [id, template] of templates.entries()) {
    const { built, low, high, crown, stamp } = template;
    // A bench template's runs name its tree, which the twigs read
    const tree = id < OAKS ? id : 0;
    const { runs, boxed, rings: baked, far } = rowOf(built, id >= OAKS);
    const firsts: number[] = [];
    let next = runRows.length + runs.length;
    for (const wood of baked) {
      firsts.push(next);
      next += wood.length;
    }
    const rings = baked.map((wood, ring) => d.vec2u(firsts[ring]!, wood.length));
    // The row packs each count of far boxes in a byte
    const most = Math.max(far.near.length, far.farthest.length);
    if (most > 0xff) throw new Error(`Template ${id} has ${most} far boxes in one view, past the 255 its row's byte counts.`);
    templateRows.push({
      low: d.vec3i(...low),
      high: d.vec3i(...high),
      runs: d.vec2u(runRows.length, runs.length),
      clusters: d.vec2u(clusterRows.length, built.clusters.length),
      crown: d.vec2i(...crown),
      wood: built.wood,
      stamp: stamps.length,
      boxed,
      rings,
      far: d.vec2u(clusterRows.length + built.clusters.length, far.near.length | (far.farthest.length << 8)),
    });
    for (const run of [...runs, ...baked.flat()]) runRows.push({ low: d.vec3f(...run.low), high: d.vec3f(...run.high), radius: run.radius, tree, kind: run.kind });
    for (const cluster of [...built.clusters, ...far.near, ...far.farthest]) clusterRows.push({ centre: d.vec3f(...cluster.centre), half: d.vec3f(...cluster.half), box: cluster.box ? 1 : 0, kind: cluster.kind });
    for (const word of stamp) stamps.push(word);
    yield (id + 1) / templates.length;
  }
  return { templates, OAKS, templateRows, runRows, clusterRows, stamps };
}
export type Library = ReturnType<typeof rowsOf> extends Generator<unknown, infer Rows> ? Rows : never;

/** Builds the library's rows at once. */
export const rowsNow = (planted: readonly Planted[]) => {
  const rows = rowsOf(planted);
  let step = rows.next();
  while (!step.done) step = rows.next();
  return step.value;
};

/** Lets the page run its waiting tasks, without the 4 ms a nested `setTimeout` waits each time. */
const gap = () =>
  new Promise<void>((resume) => {
    const { port1, port2 } = new MessageChannel();
    port1.onmessage = () => resume();
    port2.postMessage(0);
  });

/**
 * Builds the library's rows, giving the page a frame whenever `budget` milliseconds have gone and
 * telling `onProgress` the share built.
 */
export async function bake(planted: readonly Planted[] = [], onProgress?: (share: number) => void, budget = 8) {
  const rows = rowsOf(planted);
  let since = performance.now();
  for (;;) {
    const step = rows.next();
    if (step.done) return step.value;
    if (performance.now() - since > budget) {
      onProgress?.(step.value);
      await gap();
      since = performance.now();
    }
  }
}
