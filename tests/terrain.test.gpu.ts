import { frames } from '@typegpu/kit';
import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { d, tgpu, type TgpuBuffer, type TgpuRoot } from 'typegpu';
import { expect, it } from 'vitest';
import * as blastsOf from '../src/effects/blasts.ts';
import * as blocksOf from '../src/world/blocks.ts';
import { Mode, SIDE } from '../src/world/bricks.ts';
import { HEIGHT_MASK, Kind, STOREYS, VOLUME } from '../src/world/cells.ts';
import * as editorOf from '../src/terrain/editor.ts';
import { heightOf, kindOf, shapeBox, treeOf, turnOf } from '../src/world/land.ts';
import * as terrainOf from '../src/terrain/terrain.ts';

const { LEVELS, MARGIN, SPAN, STEP } = terrainOf;

/** A buffer's words, copied to the CPU. */
async function wordsOf(root: TgpuRoot, buffer: TgpuBuffer<never>) {
  const gpu = root.unwrap(buffer);
  const staged = root.device.createBuffer({ size: gpu.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const encoder = root.device.createCommandEncoder();
  encoder.copyBufferToBuffer(gpu, 0, staged, 0, gpu.size);
  root.device.queue.submit([encoder.finish()]);
  await staged.mapAsync(GPUMapMode.READ);
  const words = new Uint32Array(staged.getMappedRange().slice(0));
  staged.destroy();
  return words;
}

/** The terrain's maps, looks and volume after it follows the eye through `path`, a frame at each point. */
async function filledAlong(root: TgpuRoot, path: readonly (readonly [number, number])[]) {
  const terrain = terrainOf.create(root);
  await terrain.initAsync();
  await terrain.later();
  const moves: number[] = [];
  const loop = frames.create(root, (frame) => {
    const [x, z] = path[moves.length]!;
    moves.push(terrain.record(frame, x, 220, z).moved);
  });
  for (let i = 0; i < path.length; i++) loop.run(i / 60);
  const filled = {
    origins: terrain.origins.map((origin) => [origin.x, origin.y]),
    maps: await wordsOf(root, terrain.maps as TgpuBuffer<never>),
    looks: await wordsOf(root, terrain.looks as TgpuBuffer<never>),
    volume: await wordsOf(root, terrain.volume as TgpuBuffer<never>),
    moves,
  };
  loop.destroy();
  terrain.destroy();
  return filled;
}

it('scrolls a map that follows the eye to the columns a whole fill gives, from each direction', async () => {
  const root = await gpuRoot();
  const to = [4096 + 8, -2048 + 8] as const;
  const whole = await filledAlong(root, [to]);
  const reach = STEP * 8;
  for (const [dx, dz] of [
    [1, 0],
    [1, 1],
    [0, 1],
    [-1, 1],
    [-1, 0],
    [-1, -1],
    [0, -1],
    [1, -1],
  ] as const) {
    const from = [to[0] - dx * reach, to[1] - dz * reach] as const;
    const scrolled = await filledAlong(root, [from, to]);
    expect(scrolled.moves[1]! & 0b1111, `levels 0 to 3 move from ${dx}, ${dz}`).toBe(0b1111);
    let compared = 0;
    for (let level = 0; level < LEVELS; level++) {
      if (scrolled.origins[level]!.join() !== whole.origins[level]!.join()) continue;
      const at = level * SPAN * SPAN;
      expect(scrolled.maps.subarray(at, at + SPAN * SPAN), `level ${level}'s map from ${dx}, ${dz}`).toEqual(
        whole.maps.subarray(at, at + SPAN * SPAN),
      );
      expect(scrolled.looks.subarray(at * 2, (at + SPAN * SPAN) * 2), `level ${level}'s looks from ${dx}, ${dz}`).toEqual(
        whole.looks.subarray(at * 2, (at + SPAN * SPAN) * 2),
      );
      compared++;
    }
    expect(compared, `levels compared from ${dx}, ${dz}`).toBeGreaterThanOrEqual(4);
    // The volume, standing over the land, fills from level 0's base, which scrolls with its map
    expect(scrolled.volume.filter((word) => word !== 0).length).toBeGreaterThan(scrolled.volume.length / 8);
    expect(scrolled.volume, `the volume from ${dx}, ${dz}`).toEqual(whole.volume);
  }
  root.destroy();
}, 120_000);

it('lays bricks of every width, of rules past a palette and an opening over the volume as the CPU does, before and after it moves and its cache starts again', async () => {
  const root = await gpuRoot();
  const blocks = blocksOf.create();
  let editor!: ReturnType<typeof editorOf.create>;
  const terrain = terrainOf.create(root, (editing) => (editor = editorOf.create(root, blocks, editing, { size: 8192 })));
  await terrain.initAsync();
  await terrain.later();
  const eye = [4096 + 8, 220, -2048 + 8];
  const loop = frames.create(root, (frame) => {
    blocks.work();
    terrain.record(frame, eye[0]!, eye[1]!, eye[2]!);
  });
  let time = 0;
  const run = async (count: number) => {
    for (let n = 0; n < count; n++) {
      loop.run((time += 1 / 60));
      await root.device.queue.onSubmittedWorkDone();
    }
  };
  const differing = async () => {
    const adopted = blocks.adopted;
    await run(4);
    for (let n = 0; n < 20 && blocks.adopted === adopted; n++) await run(1);
    const { origin, voxels } = await terrain.volume.read();
    let count = 0;
    for (let cell = 0; cell < VOLUME * VOLUME * STOREYS; cell++) {
      const [x, z, y] = [cell % VOLUME, Math.floor(cell / VOLUME) % VOLUME, Math.floor(cell / VOLUME / VOLUME)];
      if (((voxels[cell >> 2]! >>> ((cell & 3) * 8)) & 0xff) !== blocks.get(origin.x + x, origin.z + y, origin.y + z)) count++;
    }
    return count;
  };
  await run(4);
  for (let n = 0; n < 40 && !blocks.ready; n++) await run(1);
  expect(await differing()).toBe(0);

  // Bricks along the volume's middle with 2, 3, 5 and 17 rules, and one with 324, past a palette
  const kinds = Object.values(Kind);
  const widths = () => {
    const [x0, y0, z0] = [terrain.origins[0]!.x + MARGIN, terrain.floor + 48, terrain.origins[0]!.y + MARGIN + 48];
    const brick = (n: number, kind: number, mode: number, marks: (cell: number) => boolean): blocksOf.Shape => {
      const bits = new Uint32Array(SIDE ** 3 / 32);
      for (let cell = 0; cell < SIDE ** 3; cell++) if (marks(cell)) bits[cell >> 5]! |= 1 << (cell & 31);
      return { min: [x0 + n * SIDE, y0, z0], size: [SIDE, SIDE, SIDE], kind, mode, bits };
    };
    const shapes = [2, 3, 5, 17].flatMap((rules, n) =>
      kinds.slice(0, rules).map((kind, k) => brick(n, kind, Mode.all, (cell) => cell % rules === k)),
    );
    for (const [k, kind] of kinds.entries()) shapes.push(brick(4, kind, Mode.coat, (cell) => Math.floor((cell % 324) / 18) === k));
    for (const [k, kind] of kinds.entries()) shapes.push(brick(4, kind, Mode.fill, (cell) => (cell % 324) % 18 === k));
    blocks.stamp(shapes);
    return [x0, y0, z0] as const;
  };
  const [x0, y0, z0] = widths();
  // And a crater open to the sky beside them
  blocks.stamp(blastsOf.crater([x0 + 100.5, terrain.floor + 40, z0 + 40.5], 6, 1, blastsOf.HEAVY));
  for (let n = 0; n < 60 && blocks.working; n++) await run(1);
  expect(
    [1, 2, 4, 8, 16].map((width) => blocks.bricks.brick(Math.floor(x0 / SIDE) + Math.log2(width), y0 / SIDE, z0 / SIDE)?.width),
  ).toEqual([1, 2, 4, 8, 16]);
  expect(await differing()).toBe(0);

  // A brick along, then away out of reach and back
  eye[0]! += SIDE;
  expect(await differing()).toBe(0);
  eye[0]! += 2000;
  await differing();
  eye[0]! -= 2000;
  expect(await differing()).toBe(0);

  // Out there the same bricks again, which with these overfill the cache, so it starts again there and back here
  eye[0]! += 2000;
  await differing();
  widths();
  for (let n = 0; n < 60 && blocks.working; n++) await run(1);
  expect(await differing()).toBe(0);
  expect(editor.cached.lives).toBe(2);
  eye[0]! -= 2000;
  expect(await differing()).toBe(0);
  expect(editor.cached.lives).toBe(3);
  loop.destroy();
  terrain.destroy();
  root.destroy();
}, 120_000);

/** A terrain with an editor whose pool holds `pooled` tiles, over blocks that read its maps, following `eye`. */
async function edited(eye: number[], pooled?: number) {
  const root = await gpuRoot();
  let terrain!: terrainOf.Terrain;
  const blocks = blocksOf.create((x, z) => terrain.landAt(x, z));
  let editor!: ReturnType<typeof editorOf.create>;
  let store!: terrainOf.Editing['store'];
  terrain = terrainOf.create(root, (editing) => {
    store = editing.store;
    return (editor = editorOf.create(root, blocks, editing, { pooled }));
  });
  await terrain.initAsync();
  await terrain.later();
  const loop = frames.create(root, (frame) => {
    blocks.work();
    terrain.record(frame, eye[0]!, eye[1]!, eye[2]!);
  });
  let time = 0;
  const run = async (count: number) => {
    for (let n = 0; n < count; n++) {
      loop.run((time += 1 / 60));
      await root.device.queue.onSubmittedWorkDone();
    }
  };
  /** Runs until the volume holds the eye and the shapes are in, then until what waited is laid and read back. */
  const settle = async (after = 8) => {
    for (let n = 0; n < 200 && (!blocks.ready || blocks.working); n++) await run(1);
    await run(after);
  };
  /** Each level's map now, read at a column: undefined where the level does not hold it; `runs` gives the bottom and top of each run its cell there lists. */
  const maps = async () => {
    const words = await wordsOf(root, terrain.maps as TgpuBuffer<never>);
    const origins = terrain.origins.map((origin) => [origin.x, origin.y] as const);
    const indexOf = (level: number, x: number, z: number) => {
      const [cx, cz] = [Math.floor((x - origins[level]![0]) / 2 ** level), Math.floor((z - origins[level]![1]) / 2 ** level)];
      return cx < 0 || cz < 0 || cx >= SPAN || cz >= SPAN ? undefined : (level * SPAN + cz) * SPAN + cx;
    };
    const read = (level: number, x: number, z: number) => {
      const at = indexOf(level, x, z);
      return at === undefined ? undefined : words[at]!;
    };
    const runs = (level: number, x: number, z: number) => {
      const block = words[terrainOf.HANDLES + indexOf(level, x, z)!]!;
      return Array.from(words.subarray(block + 1, block + 1 + (block && words[block]! & 0xffff)), (run) => [
        run & 0x7ff,
        (run >>> 11) & 0x7ff,
      ]);
    };
    return Object.assign(read, { runs, listed: (level: number, x: number, z: number) => runs(level, x, z).length > 0 });
  };
  const destroy = () => {
    loop.destroy();
    terrain.destroy();
    root.destroy();
  };
  return { root, blocks, terrain, editor: () => editor, store: () => store, run, settle, maps, destroy };
}

/** A flat plain at height 207 and 208, and a big crater's place on it. */
const PLAIN = [4096 + 8, -2048 + 8] as const;
const SITE = [PLAIN[0] + 0.5, 207, PLAIN[1] + 0.5] as const;
/** Every level's words over the columns within `reach` of `x, z` that both `a` and `b` hold, and how many that is. */
function within(a: Maps, b: Maps, x: number, z: number, reach: number) {
  const pairs: [number, number][][] = Array.from({ length: LEVELS }, () => []);
  for (let level = 0; level < LEVELS; level++) {
    const step = 2 ** level;
    for (let cz = Math.floor((z - reach) / step) * step; cz < z + reach; cz += step) {
      for (let cx = Math.floor((x - reach) / step) * step; cx < x + reach; cx += step) {
        const [p, q] = [a(level, cx, cz), b(level, cx, cz)];
        if (p !== undefined && q !== undefined) pairs[level]!.push([p, q]);
      }
    }
  }
  return pairs.map((level) => ({ held: level.length, differ: level.filter(([p, q]) => p !== q).length }));
}
type Maps = Awaited<ReturnType<Awaited<ReturnType<typeof edited>>['maps']>>;

it("lays the same maps for a crater past the volume's floor as for one the volume holds", async () => {
  const laid: Maps[] = [];
  for (const y of [220, 270]) {
    const at = await edited([PLAIN[0], y, PLAIN[1]]);
    await at.settle();
    at.blocks.stamp(blastsOf.crater(SITE, 48, 1, blastsOf.HEAVY));
    await at.settle();
    const maps = await at.maps();
    laid.push(maps);
    if (y === 220) {
      // Level 0 stands where the volume's land does, over the bowl and around it
      let [held, differ] = [0, 0];
      for (let z = PLAIN[1] - 64; z < PLAIN[1] + 64; z++) {
        for (let x = PLAIN[0] - 64; x < PLAIN[0] + 64; x++) {
          if (!at.blocks.holds(x, z)) continue;
          held++;
          if ((maps(0, x, z)! & HEIGHT_MASK) !== at.blocks.ground(x, z)) differ++;
        }
      }
      expect({ held, differ }).toEqual({ held: 120 * 120, differ: 0 });
    } else {
      // The bowl reaches under the floor, and the CPU reads its bottom from the maps
      const bottom = maps(0, PLAIN[0], PLAIN[1])! & HEIGHT_MASK;
      expect(bottom).toBeLessThan(at.terrain.floor);
      expect(at.blocks.top(PLAIN[0], PLAIN[1])).toBe(bottom);
    }
    at.destroy();
  }
  const compared = within(laid[0]!, laid[1]!, PLAIN[0], PLAIN[1], 96);
  expect(compared.map((level) => level.differ)).toEqual(compared.map(() => 0));
  expect(compared[0]!.held).toBe(192 * 192);
}, 120_000);

it('opens a big crater under a cliff to the sky, in the volume and the maps', async () => {
  const at = await edited([PLAIN[0], 220, PLAIN[1]]);
  await at.settle();
  // A cliff forty cells high over the burst's side
  const [x, z] = PLAIN;
  const size = [40, 40, 40] as const;
  at.blocks.stamp([
    { min: [x - 40, 207, z - 20], size, kind: Kind.soil, mode: Mode.all, bits: new Uint32Array(Math.ceil(40 ** 3 / 32)).fill(~0) },
  ]);
  at.blocks.stamp(blastsOf.crater(SITE, 6, 1, blastsOf.HEAVY));
  await at.settle();
  // No rock is left over the bowl, past the stamp's own box too, and the cliff beside it stands
  for (let y = 207; y < 247; y++) expect(at.blocks.get(x - 2, y, z)).toBe(Kind.air);
  const maps = await at.maps();
  expect(at.blocks.ground(x - 2, z)).toBeLessThan(207);
  expect(maps(0, x - 2, z)! & HEIGHT_MASK).toBe(at.blocks.ground(x - 2, z));
  expect(maps(0, x - 30, z)! & HEIGHT_MASK).toBe(247);
  at.destroy();
}, 120_000);

it('puts the maps back as generated when an edit is undone', async () => {
  const at = await edited([PLAIN[0], 220, PLAIN[1]]);
  await at.settle();
  const [x, z] = PLAIN;
  const before = await at.maps();
  const ground = at.blocks.ground(x, z);
  at.blocks.place([[x, ground, z, Kind.stone]]);
  await at.settle();
  expect((await at.maps())(0, x, z)! & HEIGHT_MASK).toBe(ground + 1);
  at.blocks.place([[x, ground, z, Kind.air]]);
  await at.settle();
  const compared = within(await at.maps(), before, x, z, 64);
  expect(compared.map((level) => level.differ)).toEqual(compared.map(() => 0));
  at.destroy();
}, 120_000);

it('lays a crater made far out as one made nearby, on every map, after a blast burnt the land around it', async () => {
  const [x, z] = PLAIN;
  const session = async (from: number) => {
    const eye = [x + from, 220, z];
    const at = await edited(eye);
    await at.settle();
    const unburnt = await at.maps();
    // A big blast's footprint, as the scene burns it, its burst twenty columns off
    at.terrain.burn([{ x: x + 20.5, z: z + 0.5, reach: 430, seed: 0.37 }]);
    await at.settle();
    expect(within(await at.maps(), unburnt, x, z, 80).every((level) => level.held === 0 || level.differ > 0)).toBe(true);
    at.blocks.stamp(blastsOf.crater(SITE, 48, 1, blastsOf.HEAVY));
    await at.settle();
    const seen = [await at.maps()];
    if (from) {
      eye[0] = x;
      await at.settle(30);
      seen.push(await at.maps());
    }
    at.destroy();
    return seen;
  };
  const near = await session(0);
  const far = await session(360);
  const afar = within(far[0]!, near[0]!, x, z, 80);
  const arrived = within(far[1]!, near[0]!, x, z, 80);
  expect(afar.map((level) => level.differ)).toEqual(afar.map(() => 0));
  expect(arrived.map((level) => level.differ)).toEqual(arrived.map(() => 0));
  expect(afar[0]!.held).toBe(0);
  expect(afar[2]!.held).toBe(40 * 40);
  expect(arrived[0]!.held).toBe(160 * 160);
}, 120_000);

it('fills a burn generated ahead as one generated as it burns, and one it did not foresee as before', async () => {
  const [x, z] = PLAIN;
  const site = { x: x + 20.5, z: z + 0.5, reach: 430, seed: 0.37 };
  const burnt = async (foreseen?: terrainOf.Burn) => {
    const at = await edited([x, 220, z]);
    await at.settle();
    if (foreseen) {
      at.terrain.prepare(foreseen);
      await at.run(60);
    }
    at.terrain.burn([site]);
    await at.run(1);
    const read = async () => [
      await wordsOf(at.root, at.terrain.maps as TgpuBuffer<never>),
      await wordsOf(at.root, at.terrain.looks as TgpuBuffer<never>),
    ];
    const seen = [await read()];
    await at.settle();
    seen.push(await read());
    at.destroy();
    return seen;
  };
  const generated = await burnt();
  expect(await burnt(site)).toEqual(generated);
  expect(await burnt({ ...site, x: site.x + 200 })).toEqual(generated);
}, 120_000);

it('derives the tiles a small pool dropped again to the same maps', async () => {
  const [x, z] = PLAIN;
  const session = async (pooled?: number) => {
    const eye = [x, 220, z];
    const at = await edited(eye, pooled);
    await at.settle();
    // Two craters of some fifty tiles each, more than the small pool holds
    at.blocks.stamp(blastsOf.crater(SITE, 48, 1, blastsOf.HEAVY));
    at.blocks.stamp(blastsOf.crater([SITE[0] + 200, at.terrain.landAt(x + 200, z)!, SITE[2]], 48, 2, blastsOf.HEAVY));
    await at.settle(20);
    const seen = [await at.maps()];
    eye[0] = x + 2000;
    await at.settle(20);
    eye[0] = x;
    await at.settle(20);
    seen.push(await at.maps());
    const { derived } = at.editor().cached;
    at.destroy();
    return { seen, derived };
  };
  const whole = await session();
  const small = await session(64);
  expect(small.derived).toBeGreaterThan(whole.derived);
  for (const [n, seen] of small.seen.entries()) {
    const compared = within(seen, whole.seen[n]!, x + 100, z, 200);
    expect(
      compared.map((level) => level.differ),
      `the maps ${n ? 'after the trip' : 'at first'}`,
    ).toEqual(compared.map(() => 0));
  }
}, 120_000);

it("lays a tile whose runs found no room in a slot just given to it as generated, never as the slot's last tile", async () => {
  const [x, z] = PLAIN;
  const eye = [x, 220, z];
  const at = await edited(eye, 1);
  await at.settle();
  // Floating blocks over one tile fill the one slot with their lists
  const gaps = [-4, 0, 4].flatMap((dz) => [-4, 0, 4].map((dx) => [dx, dz] as const));
  at.blocks.place(gaps.map(([dx, dz]) => [x + dx, at.blocks.ground(x + dx, z + dz) + 4, z + dz, Kind.stone] as const));
  await at.settle();
  const maps = await at.maps();
  expect(gaps.every(([dx, dz]) => maps.listed(0, x + dx, z + dz))).toBe(true);
  // Far enough off that no lay there gives a block back, with room for four lists, floating blocks
  // elsewhere in another tile take the slot and find too little
  const bx = x + 640;
  eye[0] = bx;
  await at.settle(30);
  const before = await at.maps();
  const available = await at.store().heap.read();
  at.store().heap.write({ tops: Array.from({ length: 10 }, (_, c) => (c === 0 ? 4 : 0)), freed: 0, failed: 0 });
  // Observe the failed derive before its bed receipt schedules a retry.
  const capture = at.terrain.water.captureBeds;
  at.terrain.water.captureBeds = () => {};
  const own = gaps.map(([dx, dz]) => [dx + 2, dz + 2] as const);
  at.blocks.place(own.map(([dx, dz]) => [bx + dx, at.blocks.ground(bx + dx, z + dz) + 4, z + dz, Kind.stone] as const));
  await at.settle();
  const after = await at.maps();
  const moved = [...gaps, ...own].filter(
    ([dx, dz]) => after(0, bx + dx, z + dz) !== before(0, bx + dx, z + dz) || after.listed(0, bx + dx, z + dz),
  );
  expect(moved).toEqual([]);
  // The four blocks it took come back, and so do the lists the slot held
  const heap = await at.store().heap.read();
  expect([heap.tops[0], heap.failed]).toEqual([4 + gaps.length, gaps.length - 4]);
  at.store().heap.write({ ...heap, tops: [heap.tops[0]!, ...available.tops.slice(1)] });
  at.terrain.water.captureBeds = capture;
  await at.settle(18);
  const retried = await at.maps();
  expect(own.every(([dx, dz]) => retried.listed(0, bx + dx, z + dz))).toBe(true);
  at.destroy();
}, 120_000);

it('keeps the gap in a wider cell where at least half its columns hold it, and closes it where fewer do', async () => {
  const [x, z] = PLAIN;
  const at = await edited([x, 220, z]);
  await at.settle();
  const origin = at.terrain.origins[4]!;
  const [cx, cz] = [x - ((x - origin.x) & 15), z - ((z - origin.y) & 15)];
  // A floating slab over half of one cell of level 4, and over one column fewer of the next
  const slab = (left: number, columns: number) => {
    at.blocks.place(Array.from({ length: columns }, (_, n) => [left + (n & 7), 215, cz + (n >> 3), Kind.stone] as const));
  };
  slab(cx, 128);
  slab(cx + 16, 127);
  await at.settle();
  const maps = await at.maps();
  expect(maps.runs(4, cx, cz)[1]).toEqual([215, 216]);
  expect(maps.runs(4, cx + 16, cz)).toEqual([[0, maps(4, cx + 16, cz)! & HEIGHT_MASK]]);
  at.destroy();
}, 120_000);

it('lays the wider levels from the edited columns under each cell as their mean, sunk or risen, where none has a gap', async () => {
  const at = await edited([PLAIN[0], 220, PLAIN[1]]);
  await at.settle();
  const before = await at.maps();
  at.blocks.stamp(blastsOf.crater(SITE, 48, 1, blastsOf.HEAVY));
  await at.settle();
  const after = await at.maps();
  const heightOf = (word: number) => word & HEIGHT_MASK;
  /** A wide cell's top and kind from its level 0 columns: a column is edited where its word changed. */
  const expected = (level: number, x0: number, z0: number) => {
    const side = 2 ** level;
    const all = side * side;
    const columns: { height: number; was: number; word: number }[] = [];
    for (let z = z0; z < z0 + side; z++) {
      for (let x = x0; x < x0 + side; x++) {
        const [word, was] = [after(0, x, z)!, before(0, x, z)!];
        if ((word & 0xffff) !== (was & 0xffff)) columns.push({ height: heightOf(word), was: heightOf(was), word });
      }
    }
    const cell = before(level, x0, z0)! & 0xffff;
    if (columns.length === 0) return cell;
    let tallest = columns[0]!;
    for (const column of columns) if (column.height >= tallest.height) tallest = column;
    const nearest = (height: number) => {
      let near = tallest;
      for (const column of columns) if (Math.abs(column.height - height) < Math.abs(near.height - height)) near = column;
      return (near.word & 0xffff & ~HEIGHT_MASK) | height;
    };
    const sum = columns.reduce((total, column) => total + column.height, 0);
    if (columns.length * 2 >= all) return nearest(Math.round(sum / columns.length));
    const lowered = columns.reduce((total, column) => total + column.was - column.height, 0);
    const stood = columns.reduce((total, column) => total + column.was, 0);
    if (lowered * 2 >= all) {
      const sunk = nearest(Math.max(0, Math.round(stood / columns.length - lowered / all)));
      return heightOf(sunk) < heightOf(cell) ? sunk : cell;
    }
    let risen: (typeof columns)[number] | undefined;
    for (const column of columns) if (column.height > column.was && column.height >= (risen?.height ?? 0)) risen = column;
    return risen && risen.height > heightOf(cell) ? risen.word & 0xffff : cell;
  };
  const differ = Array.from({ length: LEVELS }, (_, level) => {
    let count = 0;
    const side = 2 ** level;
    for (let z = PLAIN[1] - 64; z < PLAIN[1] + 64; z += side) {
      for (let x = PLAIN[0] - 64; x < PLAIN[0] + 64; x += side) {
        const [x0, z0] = [Math.floor(x / side) * side, Math.floor(z / side) * side];
        if (after(0, x0, z0) === undefined || after(0, x0 + side - 1, z0 + side - 1) === undefined) continue;
        // A cell over a column with a gap, as the blast leaves under its rim, takes its runs' vote
        if (Array.from({ length: side * side }, (_, k) => after.listed(0, x0 + (k % side), z0 + Math.floor(k / side))).some(Boolean))
          continue;
        if ((after(level, x0, z0)! & 0xffff) !== expected(level, x0, z0)) count++;
      }
    }
    return count;
  });
  expect(differ).toEqual(differ.map(() => 0));
  at.destroy();
}, 120_000);

it("fills a birch crown's ring boxes in the volume", async () => {
  let trees = 0;
  let holes = 0;
  for (const [x0, y0, z0] of [
    [3700, 50, -2840],
    [-20, 255, -4004],
  ] as const) {
    const at = await edited([x0, y0, z0]);
    await at.settle();
    const maps = await at.maps();
    const origin = at.terrain.origins[0]!;
    for (let z = origin.y; z < origin.y + SPAN; z++) {
      for (let x = origin.x; x < origin.x + SPAN; x++) {
        const column = maps(0, x, z)!;
        const tree = treeOf(column);
        if (!at.blocks.holds(x, z) || tree.tall === 0 || tree.leaf !== Kind.birch || kindOf(column) === Kind.ash) continue;
        const trunk = d.vec2i(x + tree.offset.x, z + tree.offset.y);
        const foot = [trunk.x, heightOf(column) + tree.rise, trunk.y] as const;
        trees++;
        // The lobe's turn rolls the noise's seed, which the CPU reads only in a simulation
        const turn = tgpu['~unstable'].simulate(() => turnOf(trunk)).value;
        for (let n = 1; n <= 5; n++) {
          const { low, size } = shapeBox(tree.leaf, tree.tall, turn, n);
          for (let dy = 0; dy < size.y; dy++) {
            for (let dz = 0; dz < size.z; dz++) {
              for (let dx = 0; dx < size.x; dx++) {
                const [cx, cy, cz] = [foot[0] + low.x + dx, foot[1] + low.y + dy, foot[2] + low.z + dz];
                if (at.blocks.holds(cx, cz) && at.blocks.get(cx, cy, cz) === Kind.air) holes++;
              }
            }
          }
        }
      }
    }
    at.destroy();
  }
  expect(trees).toBeGreaterThanOrEqual(30);
  expect(holes).toBe(0);
}, 240_000);
