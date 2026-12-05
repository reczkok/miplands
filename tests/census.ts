import tgpu, { d, std, type TgpuRoot } from 'typegpu';
import { tileKey } from '../src/world/bricks.ts';
import { VOLUME } from '../src/world/cells.ts';
import { columnAt, heightOf, stillOf, UNBLASTED } from '../src/world/land.ts';
import { recordIn } from '../src/water/pools.ts';
import type { Scene } from '../src/app/scene.ts';
import { SETTLE, settledKeyOf } from '../src/terrain/terrain.ts';

/** Tiles `x0..x1, z0..z1`, inclusive. */
export type Box = readonly [number, number, number, number];

const SIDE = 16;

/** Each tile of a box's generated water, in cells: its still water over its land as generated. */
export async function generatedIn(r: TgpuRoot, box: Box) {
  const [x0, z0, x1, z1] = box;
  const [w, h] = [(x1 - x0 + 1) * SIDE, (z1 - z0 + 1) * SIDE];
  const corner = r.createUniform(d.vec2i, d.vec2i(x0 * SIDE, z0 * SIDE));
  const out = r.createMutable(d.arrayOf(d.f32, w * h));
  const size = r.createUniform(d.vec2u, d.vec2u(w, h));
  const pipeline = r.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= size.$.x || id.y >= size.$.y) return;
      const made = columnAt(corner.$ + d.vec2i(d.i32(id.x), d.i32(id.y)), 1, UNBLASTED);
      out.$[id.y * size.$.x + id.x] = std.select(d.f32(0), std.max(stillOf(made.still) - d.f32(heightOf(made.column)), 0), made.still > 0);
    }),
  });
  pipeline.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8));
  const columns = await out.read();
  const tiles = new Map<number, number>();
  for (let tz = z0; tz <= z1; tz++) {
    for (let tx = x0; tx <= x1; tx++) {
      let sum = 0;
      for (let z = 0; z < SIDE; z++) for (let x = 0; x < SIDE; x++) sum += columns[((tz - z0) * SIDE + z) * w + (tx - x0) * SIDE + x]!;
      tiles.set(tileKey(tx, tz), sum);
    }
  }
  return tiles;
}

/**
 * All the water in a box of tiles, in cells, by where it is held: the window's columns and their
 * other spaces, the slots' columns and records, settled tiles' records, the lake's reservoir, and
 * the generator's water in every tile none of those holds.
 */
export async function census(scene: Scene, box: Box, generated: Map<number, number>) {
  const { fluid, terrain } = scene;
  const [held, all] = await Promise.all([terrain.pools.read(), fluid.cells.read()]);
  const f32 = new Float32Array(1);
  const u32 = new Uint32Array(f32.buffer);
  const recorded = (slot: number, lid: number) => {
    let sum = 0;
    for (let n = 0; ; n++) {
      const record = recordIn(held.words, slot, lid, n);
      if (record === undefined) break;
      u32[0] = held.words[record + 1]!;
      sum += f32[0]!;
    }
    return sum;
  };
  const settled = new Map<number, { level: number; volume: number; state: number }>();
  for (const entry of held.settled) if (entry.state & SETTLE.settled) settled.set(entry.key >>> 0, entry);
  const lake = (fluid as { lake?: { owned: ReadonlySet<number>; water: number; members: ReadonlyMap<number, Iterable<number>> } }).lake;
  const parts = { window: 0, slots: 0, records: 0, settled: 0, lake: lake?.water ?? 0, generated: 0 };
  const [x0, z0, x1, z1] = box;
  /** Tiles the lake owns that still hold a slot, and its water, which the total leaves out. */
  const doubled = { tiles: 0, water: 0 };
  for (let tz = z0; tz <= z1; tz++) {
    for (let tx = x0; tx <= x1; tx++) {
      const key = tileKey(tx, tz);
      const cell = (lid: number) => {
        const [x, z] = [tx * SIDE + (lid & 15), tz * SIDE + (lid >>> 4)];
        const at = all.columns[(((z % VOLUME) + VOLUME) % VOLUME) * VOLUME + (((x % VOLUME) + VOLUME) % VOLUME)]!;
        return at.owner.x === x && at.owner.y === z ? at : undefined;
      };
      if (cell(0)) {
        for (let lid = 0; lid < 256; lid++) {
          const at = cell(lid)!;
          parts.window += at.water;
          for (let k = 0; k < at.shelves >>> 17; k++) parts.window += all.spaces[(at.shelves & 0x1ffff) + k]!.water;
        }
        continue;
      }
      if (lake?.owned.has(key)) {
        const slot = terrain.claimedOf(tx, tz);
        if (slot >= 0) {
          doubled.tiles++;
          for (let lid = 0; lid < 256; lid++) doubled.water += held.depths[slot * 256 + lid]!;
        }
        continue;
      }
      const slot = terrain.claimedOf(tx, tz);
      if (slot >= 0 && held.written[slot]) {
        for (let lid = 0; lid < 256; lid++) {
          parts.slots += held.depths[slot * 256 + lid]!;
          parts.records += recorded(slot, lid);
        }
        continue;
      }
      const record = settled.get(settledKeyOf(tx, tz) >>> 0);
      if (record && !(record.state & SETTLE.lake)) {
        parts.settled += record.volume;
        continue;
      }
      if (record && lake?.members.has(key)) {
        for (const h of lake.members.get(key)!) parts.settled += h === 4095 ? 0 : Math.max(record.level - h, 0);
        continue;
      }
      parts.generated += generated.get(key) ?? 0;
    }
  }
  const total = Object.values(parts).reduce((a, b) => a + b, 0);
  return { total, ...parts, doubled };
}
