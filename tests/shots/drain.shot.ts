import { mkdirSync, writeFileSync } from 'node:fs';
import { d } from 'typegpu';
import { it } from 'vitest';
import type { Tick } from '../../src/tools/brushes.ts';
import { DRAFT, Kind, SEA, VOLUME } from '../../src/world/cells.ts';
import { AWAKE, LEVELS, MARGIN, SETTLE as SETTLES, SETTLED_ENTRIES, SPAN as MAP, settledKeyOf, WATERS } from '../../src/terrain/terrain.ts';
import { placeOf, tileKey } from '../../src/world/bricks.ts';
import { lakeNear } from '../lake.ts';
import { stage } from '../shoot.ts';

/**
 * A lake drained by a carve at its shore: LAKE, `x,z`, a column of the lake, and the carve's
 * RADIUS, at the lake's shore along +x from it, or at AT, `x,y,z`. Every few seconds the water in
 * the window and the lake's columns past it, its level away from the hole and the awake tiles;
 * stills from over the lake. Then the player goes AWAY cells off and comes back, and the level is
 * read again. Into `shots/drain/<LABEL>/`.
 */
const LABEL = process.env.LABEL ?? 'base';
const LAKE = (process.env.LAKE ?? '4011,-3200').split(',').map(Number) as [number, number];
const RADIUS = Number(process.env.RADIUS ?? 24);
const AFTER = Number(process.env.AFTER ?? 40);
const EVERY = Number(process.env.EVERY ?? 2);
const AWAY = Number(process.env.AWAY ?? 1200);
const STILLS = process.env.STILLS !== '0';
const SPAN = Number(process.env.SPAN ?? 1024);
/** Seconds past AFTER to wait at most for every tile to sleep, reading the lake each 10 s. */
const SETTLE = Number(process.env.SETTLE ?? 0);
/**
 * RESERVOIR=1 gives the lake a reservoir over its tiles before the carve; RESERVOIR=find leaves the
 * carve to find it, and reports the frames and time that took and how its tiles match. Without it
 * no reservoir begins.
 */
const RESERVOIR = process.env.RESERVOIR === '1';
const FIND = process.env.RESERVOIR === 'find';
/** POUR, `rate,seconds,reach`, pours water on the lake at AT for that long in place of the carve. */
const POUR = (process.env.POUR ?? '').split(',').filter(Boolean).map(Number);
const DIR = new URL(`../../shots/drain/${LABEL}/`, import.meta.url);

it('drains a lake', async () => {
  mkdirSync(DIR, { recursive: true });
  const lines: string[] = [];
  const log = (line: string) => {
    lines.push(line);
    writeFileSync(new URL('report.txt', DIR), `${lines.join('\n')}\n`);
  };
  const { corner, height, still, lake, area, edge, seed, tiles, members, square } = await lakeNear(LAKE, SPAN);
  const [tx0, tz0, tx1, tz1] = square;
  log(`lake at ${LAKE}: ${area} columns, ${tiles} tiles${edge ? ', reaching past the square' : ''}; AWAKE ${AWAKE}`);
  // The carve: at the shore along +x from LAKE
  let hole = (process.env.AT ?? '').split(',').filter(Boolean).map(Number) as [number, number, number] | [];
  if (hole.length === 0) {
    const row = Math.floor(seed / SPAN);
    let x = seed % SPAN;
    while (x < SPAN - 1 && lake[row * SPAN + x + 1]) x++;
    hole = [corner[0] + x, SEA - 1, corner[1] + row];
  }
  const [hx, hy, hz] = hole as [number, number, number];

  const shot = await stage(STILLS ? 640 : 160, STILLS ? 360 : 90, { seeded: false });
  const { scene, root } = shot;
  const { player, blocks, terrain, fluid } = scene;
  if (!player.flying) player.toggleFlying();
  scene.day.hour = 12;
  // EYE, `x,y,z`, stands the eye, and so the window, elsewhere
  const eye = (process.env.EYE ? process.env.EYE.split(',').map(Number) : [hx - 20, SEA + 50, hz + 0.5]) as [number, number, number];
  const look = (at: [number, number, number]) => {
    const [dx, dy, dz] = [at[0] - eye[0], at[1] - eye[1], at[2] - eye[2]];
    player.velocity.fill(0);
    player.face(Math.atan2(-dx, -dz), Math.atan2(dy, Math.hypot(dx, dz)));
    player.position.splice(0, 3, eye[0], eye[1] - (player.eye[1] - player.position[1]!), eye[2]);
  };
  // With FIND, the frames from the carve until the lake is found
  let since = -1;
  const hold = () => {
    look([hx - 80, SEA, hz]);
    if (since < 0) return;
    since++;
    if (!fluid.lake) return;
    const found = fluid.lake;
    const missing = [...members.keys()].filter((key) => !found.member(key)).length;
    log(
      `found the lake ${since} frames after the carve, in ${fluid.found.ms.toFixed(0)} ms: ${found.members.size} tiles (${missing} of the probe's ${members.size} missing), ${found.owned.size} owned, head ${found.head.toFixed(4)}`,
    );
    since = -1;
  };
  for (
    let n = 0;
    n < 600 && !(blocks.ready && blocks.holds(hx - RADIUS - 4, hz - RADIUS - 4) && blocks.holds(hx + RADIUS + 4, hz + RADIUS + 4));
    n++
  ) {
    hold();
    await shot.run(1);
  }
  for (let n = 0; n < 600 && fluid.pooled.awake > 0; n++) {
    hold();
    await shot.run(1);
  }
  hold();
  await shot.run(30);

  // The window's water from the sim, at a fixed offset in each column's record; the slots' from the pools
  const columns = fluid.cells.dataType.propTypes.columns;
  const stride = d.sizeOf(columns.elementType);
  const start = Math.ceil(4 / d.alignmentOf(columns.elementType)) * d.alignmentOf(columns.elementType);
  const bytes = VOLUME * VOLUME * stride;
  const device = root.device;
  const staging = device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  // The window's other spaces: each column's shelves and each space's water
  const spaceType = fluid.cells.dataType.propTypes.spaces;
  const SPACES_AT = d.memoryLayoutOf(fluid.cells.dataType, (cells) => cells.spaces).offset;
  const spaceBytes = d.sizeOf(spaceType);
  const spaceStride = d.sizeOf(spaceType.elementType) / 4;
  const SPACE_WATER = d.memoryLayoutOf(spaceType.elementType, (space) => space.water).offset / 4;
  const SHELVES_AT = (d.memoryLayoutOf(columns.elementType, (column) => column.shelves).offset - start) / 4;
  const spaced = device.createBuffer({ size: spaceBytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const POOLED = 2 * 8192 * 256 * 4;
  const pooled = device.createBuffer({ size: POOLED, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  // The settled tiles' records: key, level, volume, state, lake
  const RECORDS = d.memoryLayoutOf(terrain.pools.dataType, (pools) => pools.settled).offset;
  const records = device.createBuffer({ size: SETTLED_ENTRIES * 20, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  // The slots' records of their columns' other spaces, for WALKTILES
  const WORDS_AT = d.memoryLayoutOf(terrain.pools.dataType, (pools) => pools.words).offset;
  const WORDS = d.sizeOf(terrain.pools.dataType.propTypes.words);
  const worded = device.createBuffer({ size: WORDS, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const measure = async () => {
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(root.unwrap(fluid.cells), start, staging, 0, bytes);
    encoder.copyBufferToBuffer(root.unwrap(terrain.pools), 0, pooled, 0, POOLED);
    encoder.copyBufferToBuffer(root.unwrap(terrain.pools), RECORDS, records, 0, SETTLED_ENTRIES * 20);
    encoder.copyBufferToBuffer(root.unwrap(fluid.cells), SPACES_AT, spaced, 0, spaceBytes);
    encoder.copyBufferToBuffer(root.unwrap(terrain.pools), WORDS_AT, worded, 0, WORDS);
    device.queue.submit([encoder.finish()]);
    await Promise.all([
      staging.mapAsync(GPUMapMode.READ),
      pooled.mapAsync(GPUMapMode.READ),
      records.mapAsync(GPUMapMode.READ),
      spaced.mapAsync(GPUMapMode.READ),
      worded.mapAsync(GPUMapMode.READ),
    ]);
    // The water in the records of the square's slots past the window: their columns' other spaces
    let slotRecords = 0;
    const floors = new Map<number, number>();
    {
      const words = new Uint32Array(worded.getMappedRange());
      const values = new Float32Array(words.buffer);
      for (let bz = tz0; bz < tz1; bz++) {
        for (let bx = tx0; bx < tx1; bx++) {
          const slot = terrain.poolOf(bx, bz);
          const [wx, wz] = [terrain.origins[0]!.x + MARGIN, terrain.origins[0]!.y + MARGIN];
          if (slot < 0 || words[slot] === 0 || (bx * 16 >= wx && bz * 16 >= wz && bx * 16 < wx + VOLUME && bz * 16 < wz + VOLUME)) continue;
          const block = words[slot]!;
          for (let at = 0; at < 256; at++) {
            const entry = words[block + 1 + at]!;
            for (let k = 0; k < ((entry >>> 12) & 0x3f); k++) {
              const record = block + 1 + 256 + ((entry & 0xfff) + k) * 12;
              slotRecords += values[record + 1]!;
              if (values[record + 1]! > 0.01)
                floors.set(words[record]! & 0xffff, (floors.get(words[record]! & 0xffff) ?? 0) + values[record + 1]!);
            }
          }
        }
      }
      worded.unmap();
    }
    const spaceWords = new Float32Array(spaced.getMappedRange());
    const recordWords = new Uint32Array(records.getMappedRange());
    const recordLevels = new Float32Array(recordWords.buffer);
    const recorded = new Map<number, { level: number; plane: boolean }>();
    for (let n = 0; n < SETTLED_ENTRIES; n++) {
      if (recordWords[n * 5] !== 0)
        recorded.set(recordWords[n * 5]!, { level: recordLevels[n * 5 + 1]!, plane: (recordWords[n * 5 + 3]! & SETTLES.plane) !== 0 });
    }
    records.unmap();
    const all = new Float32Array(staging.getMappedRange());
    const ints = new Int32Array(all.buffer);
    const depths = new Float32Array(pooled.getMappedRange());
    const window = [terrain.origins[0]!.x + MARGIN, terrain.origins[0]!.y + MARGIN] as const;
    const inWindow = (x: number, z: number) => x >= window[0] && z >= window[1] && x < window[0] + VOLUME && z < window[1] + VOLUME;
    // Each tile's water in the square, from wherever it is held, for WALKTILES
    const byTile = new Map<number, number>();
    let edges = 0;
    const into = (bx: number, bz: number, water: number, n = -1) => {
      byTile.set(tileKey(bx, bz), (byTile.get(tileKey(bx, bz)) ?? 0) + water);
      if (n >= 0 && ((n & 15) === 0 || (n & 15) === 15 || n >> 4 === 0 || n >> 4 === 15)) edges += water;
    };
    let total = 0;
    let windowed = 0;
    let windowedIn = 0;
    let spacesIn = 0;
    for (let n = 0; n < VOLUME * VOLUME; n++) {
      const at = n * (stride / 4);
      const [x, z] = [ints[at]!, ints[at + 1]!];
      if (!inWindow(x, z)) continue;
      windowed += all[at + 2]!;
      if (x < tx0 * 16 || z < tz0 * 16 || x >= tx1 * 16 || z >= tz1 * 16) continue;
      windowedIn += all[at + 2]!;
      into(x >> 4, z >> 4, all[at + 2]!, (z & 15) * 16 + (x & 15));
      const shelves = ints[at + SHELVES_AT]! >>> 0;
      for (let k = 0; k < Math.min(shelves >>> 17, 128); k++) {
        spacesIn += spaceWords[((shelves & 0x1ffff) + k) * spaceStride + SPACE_WATER]!;
        into(x >> 4, z >> 4, spaceWords[((shelves & 0x1ffff) + k) * spaceStride + SPACE_WATER]!);
      }
    }
    spaced.unmap();
    total += windowed;
    // Every tile of the square past the window: its slot's water, the reservoir's, its record's or the generator's
    let ledger = windowedIn + spacesIn + slotRecords + (fluid.lake?.water ?? 0);
    for (let bz = tz0; bz < tz1; bz++) {
      for (let bx = tx0; bx < tx1; bx++) {
        if (inWindow(bx * 16, bz * 16)) continue;
        const slot = terrain.poolOf(bx, bz);
        if (slot < 0 && fluid.lake?.owns(tileKey(bx, bz))) continue;
        const record = slot >= 0 ? undefined : recorded.get(settledKeyOf(bx, bz) >>> 0);
        for (let n = 0; n < 256; n++) {
          const i = (bz * 16 + (n >> 4) - corner[1]) * SPAN + bx * 16 + (n & 15) - corner[0];
          const water =
            slot >= 0
              ? depths[slot * 256 + n]!
              : record
                ? Math.max(Math.fround(record.level - height[i]!), 0)
                : still[i]! > 0
                  ? Math.max(Math.fround(Math.fround(still[i]! - Math.fround(DRAFT)) - height[i]!), 0)
                  : 0;
          ledger += water;
          into(bx, bz, water, n);
        }
      }
    }
    // The near gauge: the window's lake columns past the carve
    let [near, nearCount] = [0, 0];
    for (let n = 0; n < VOLUME * VOLUME; n++) {
      const at = n * (stride / 4);
      const [x, z] = [ints[at]!, ints[at + 1]!];
      const i = (z - corner[1]) * SPAN + x - corner[0];
      if (!inWindow(x, z) || i < 0 || i >= SPAN * SPAN || !lake[i] || Math.hypot(x - hx, z - hz) < RADIUS + 8 || all[at + 2]! <= 0.01)
        continue;
      near += height[i]! + all[at + 2]!;
      nearCount++;
    }
    // The lake's columns past the window: a slot's water, or the generator's
    const bands = [
      [0, 64],
      [64, 128],
      [128, 256],
      [256, 512],
      [512, 1e9],
    ].map(([from, to]) => ({ from, to, sum: 0, count: 0 }));
    let [slotted, untouched, settledColumns, planeColumns] = [0, 0, 0, 0];
    const perTile = new Map<number, { min: number; max: number; wet: number; off: number }>();
    for (let i = 0; i < SPAN * SPAN; i++) {
      if (!lake[i]) continue;
      const [x, z] = [corner[0] + (i % SPAN), corner[1] + Math.floor(i / SPAN)];
      if (inWindow(x, z)) continue;
      const slot = terrain.poolOf(Math.floor(x / 16), Math.floor(z / 16));
      const record = slot >= 0 ? undefined : recorded.get(settledKeyOf(Math.floor(x / 16), Math.floor(z / 16)) >>> 0);
      const depth =
        slot >= 0
          ? depths[slot * 256 + (z & 15) * 16 + (x & 15)]!
          : record
            ? Math.max(record.level - height[i]!, 0)
            : SEA - DRAFT - height[i]!;
      if (record) {
        settledColumns++;
        if (record.plane) planeColumns++;
      }
      if (slot >= 0) {
        slotted++;
        const key = Math.floor(z / 16) * 100000 + Math.floor(x / 16);
        const t = perTile.get(key) ?? { min: 1e9, max: -1e9, wet: 0, off: 0 };
        const rest = depths[8192 * 256 + slot * 256 + (z & 15) * 16 + (x & 15)]!;
        if (Math.abs(depth - rest) > 0.01) t.off++;
        if (depth > 0.01) {
          t.wet++;
          t.min = Math.min(t.min, height[i]! + depth);
          t.max = Math.max(t.max, height[i]! + depth);
        }
        perTile.set(key, t);
      } else if (!record) untouched++;
      total += depth;
      const away = Math.hypot(x - hx, z - hz);
      const band = bands.find(({ from, to }) => away >= from! && away < to!)!;
      band.sum += height[i]! + depth;
      band.count++;
    }
    staging.unmap();
    pooled.unmap();
    const spreads = [...perTile.values()].filter((t) => t.off > 0 && t.wet > 0).map((t) => t.max - t.min);
    const tilesLine = `drained tiles ${spreads.length}: spread <=0.05 ${spreads.filter((v) => v <= 0.05).length}, <=0.25 ${spreads.filter((v) => v <= 0.25).length}, <=1 ${spreads.filter((v) => v <= 1).length}, >1 ${spreads.filter((v) => v > 1).length}; max ${Math.max(0, ...spreads).toFixed(2)}`;
    return {
      floors,
      byTile,
      edges,
      slotRecords,
      tilesLine,
      total,
      windowed,
      ledger,
      spacesIn,
      near: near / Math.max(nearCount, 1),
      bands: bands
        .filter(({ count }) => count > 0)
        .map(({ from, sum, count }) => `${from}+:${(sum / count).toFixed(3)}`)
        .join(' '),
      slotted: Math.round(slotted / 256),
      untouched: Math.round(untouched / 256),
      settled: Math.round(settledColumns / 256),
      plane: Math.round(planeColumns / 256),
      records: recorded.size,
    };
  };
  const status = (t: number, m: Awaited<ReturnType<typeof measure>>, was?: number) => {
    const p = fluid.pooled;
    const lakeLine = fluid.lake
      ? ` | reservoir ${fluid.lake.owned.size} tiles head ${fluid.lake.head.toFixed(4)} drawn ${fluid.lake.drawn.toFixed(4)} water ${fluid.lake.water.toFixed(1)} faces ${fluid.lake.ledger.faces.toFixed(1)} joined ${fluid.lake.ledger.joined.toFixed(1)} left ${fluid.lake.ledger.left.toFixed(1)} rejoined ${fluid.lake.ledger.rejoined.toFixed(1)} | joins ${p.joined}`
      : '';
    log(
      `${t.toFixed(1)}s ledger ${m.ledger.toFixed(1)}${ledger0 === undefined ? '' : ` (${(m.ledger - ledger0).toFixed(1)})`} spaces ${m.spacesIn.toFixed(1)} records ${m.slotRecords.toFixed(1)} near ${m.near.toFixed(4)} total ${m.total.toFixed(1)}${was === undefined ? '' : ` (${(m.total - was).toFixed(1)})`} window ${m.windowed.toFixed(1)} level ${m.bands} | lake tiles slotted ${m.slotted} settled ${m.settled} (plane ${m.plane}, records ${m.records}) untouched ${m.untouched} | awake ${p.awake} stepping ${p.stepping} waiting ${p.waiting} woken ${p.woken} slept ${p.slept} refused ${p.refused} released ${p.released} settled ${p.settled} high ${fluid.awakeCount}${lakeLine}`,
    );
  };
  let ledger0: number | undefined;
  // DUMP, a list of seconds, writes the lake's surface then from above: the window's columns from the
  // sim, the rest from level 0's water words, grey for the plane, red for boxes, blue for the window
  const DUMP = new Set((process.env.DUMP ?? '').split(',').filter(Boolean).map(Number));
  const [LOW, HIGH] = [38.2, 39.9];
  const dump = async (t: number) => {
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(root.unwrap(fluid.cells), start, staging, 0, bytes);
    device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const all = new Float32Array(staging.getMappedRange());
    const ints = new Int32Array(all.buffer);
    const surface = new Float32Array(SPAN * SPAN).fill(Number.NaN);
    const kinds = new Uint8Array(SPAN * SPAN);
    for (let n = 0; n < VOLUME * VOLUME; n++) {
      const at = n * (stride / 4);
      const [x, z] = [ints[at]! - corner[0], ints[at + 1]! - corner[1]];
      if (x < 0 || z < 0 || x >= SPAN || z >= SPAN || !lake[z * SPAN + x]) continue;
      surface[z * SPAN + x] = height[z * SPAN + x]! + all[at + 2]!;
      kinds[z * SPAN + x] = 3;
    }
    staging.unmap();
    const waters = (await terrain.maps.read()).slice(WATERS);
    const origin = terrain.origins[0]!;
    let [x0, z0, x1, z1] = [SPAN, SPAN, 0, 0];
    for (let i = 0; i < SPAN * SPAN; i++) {
      if (!lake[i]) continue;
      const [x, z] = [i % SPAN, Math.floor(i / SPAN)];
      [x0, z0, x1, z1] = [Math.min(x0, x), Math.min(z0, z), Math.max(x1, x), Math.max(z1, z)];
      if (kinds[i]) continue;
      const [cx, cz] = [corner[0] + x - origin.x, corner[1] + z - origin.y];
      if (cx < 0 || cz < 0 || cx >= MAP || cz >= MAP) continue;
      const word = waters[cz * MAP + cx]!;
      kinds[i] = word & 3;
      if (kinds[i]) surface[i] = (word >>> 10) / 1024;
    }
    // Each coarser level's plane against level 0's under the same lake columns
    const against: string[] = [];
    for (let level = 1; level < 5; level++) {
      const at = terrain.origins[level]!;
      let [count, higher, lower, sum] = [0, 0, 0, 0];
      for (let i = 0; i < SPAN * SPAN; i++) {
        if (!lake[i] || kinds[i] !== 1) continue;
        const [cx, cz] = [
          Math.floor((corner[0] + (i % SPAN) - at.x) / 2 ** level),
          Math.floor((corner[1] + Math.floor(i / SPAN) - at.y) / 2 ** level),
        ];
        if (cx < 0 || cz < 0 || cx >= MAP || cz >= MAP) continue;
        const word = waters[(level * MAP + cz) * MAP + cx]!;
        if ((word & 3) !== 1) continue;
        const off = (word >>> 10) / 1024 - surface[i]!;
        count++;
        sum += off;
        if (off > 0.05) higher++;
        if (off < -0.05) lower++;
      }
      against.push(`L${level} ${count} cols mean ${(sum / Math.max(count, 1)).toFixed(3)} higher ${higher} lower ${lower}`);
    }
    log(`${t}s planes against level 0: ${against.join('; ')}`);
    const [w, h] = [x1 - x0 + 1, z1 - z0 + 1];
    const pixels = new Uint8Array(w * h * 3);
    const window = [terrain.origins[0]!.x + MARGIN - corner[0], terrain.origins[0]!.y + MARGIN - corner[1]];
    for (let z = z0; z <= z1; z++) {
      for (let x = x0; x <= x1; x++) {
        const i = z * SPAN + x;
        const o = ((z - z0) * w + (x - x0)) * 3;
        const v = Number.isNaN(surface[i]!) ? 0 : Math.max(0, Math.min(255, ((surface[i]! - LOW) / (HIGH - LOW)) * 255));
        const tint = [
          [0, 0, 0],
          [1, 1, 1],
          [1, 0.6, 0.6],
          [0.6, 0.75, 1],
        ][kinds[i]!]!;
        pixels.set(
          tint.map((c) => Math.round(v * c)),
          o,
        );
        const edge =
          ((x === window[0]! - 1 || x === window[0]! + VOLUME) && z >= window[1]! - 1 && z <= window[1]! + VOLUME) ||
          ((z === window[1]! - 1 || z === window[1]! + VOLUME) && x >= window[0]! - 1 && x <= window[0]! + VOLUME);
        if (edge) pixels.set([255, 255, 0], o);
      }
    }
    const name = new URL(`surface-${t}s.ppm`, DIR);
    writeFileSync(name, Buffer.concat([Buffer.from(`P6 ${w} ${h} 255\n`), Buffer.from(pixels)]));
  };
  // Without RESERVOIR the lake drains as the fine water alone
  fluid.findsLakes = RESERVOIR || FIND;
  if (RESERVOIR) {
    const started = fluid.startLake(members);
    for (let n = 0; n < 30; n++) {
      hold();
      await shot.run(1);
    }
    // The generator's water in the tiles it owns, against what it counts
    let generated = 0;
    for (const key of started.owned) {
      const [bx, bz] = placeOf(key);
      for (let n = 0; n < 256; n++) {
        const i = (bz * 16 + (n >> 4) - corner[1]) * SPAN + bx * 16 + (n & 15) - corner[0];
        if (still[i]! > 0) generated += Math.max(Math.fround(Math.fround(still[i]! - Math.fround(DRAFT)) - height[i]!), 0);
      }
    }
    log(
      `reservoir: ${members.size} member tiles, ${started.owned.size} owned, head ${started.head.toFixed(4)}, water ${started.water.toFixed(1)}, the generator's there ${generated.toFixed(1)}`,
    );
  }
  const before = await measure();
  ledger0 = before.ledger;
  status(0, before);
  if (STILLS) await shot.shoot(`drain/${LABEL}/0-before`);
  // The carve's volume: the ground it took in the window
  const grounds = (r: number) => {
    const out: number[] = [];
    for (let z = hz - r; z <= hz + r; z++) for (let x = hx - r; x <= hx + r; x++) out.push(blocks.ground(x, z));
    return out;
  };
  const was = grounds(RADIUS + 2);
  // The cells under the lake's level the carve may open, solid or not before it
  const box = [
    hx - RADIUS - 2,
    Math.max(hy - RADIUS - 2, 0),
    hz - RADIUS - 2,
    hx + RADIUS + 2,
    Math.ceil(SEA - DRAFT),
    hz + RADIUS + 2,
  ] as const;
  const solidBefore: boolean[] = [];
  for (let y = box[1]; y <= box[4]; y++)
    for (let z = box[2]; z <= box[5]; z++) for (let x = box[0]; x <= box[3]; x++) solidBefore.push(blocks.solid(x, y, z));
  const tick: Tick = {
    brush: 'sphere',
    target: { x: hx, y: hy, z: hz, nx: 0, ny: 1, nz: 0 },
    radius: RADIUS,
    strength: 0.5,
    inverse: true,
    kind: Kind.soil,
  };
  // The water poured: the rate on each column within reach for its seconds
  let poured = 0;
  if (POUR.length > 0) {
    const [rate, seconds, reach] = POUR as [number, number, number];
    let reached = 0;
    for (let z = -Math.ceil(reach); z <= Math.ceil(reach); z++)
      for (let x = -Math.ceil(reach); x <= Math.ceil(reach); x++) if (x * x + z * z <= reach * reach) reached++;
    poured = rate * seconds * reached;
    fluid.pour(hx + 0.5, hz + 0.5, { water: rate, seconds, reach });
    log(
      `pour at ${hx},${hz} (${lake[(hz - corner[1]) * SPAN + hx - corner[0]] ? 'on the lake' : 'off the lake'}): ${rate} a second on ${reached} columns for ${seconds} s, ${poured.toFixed(1)} cells`,
    );
  } else {
    scene.brushes.apply(tick);
    scene.brushes.lift();
  }
  if (FIND) since = 0;
  for (let n = 0; n < 120; n++) {
    hold();
    await shot.run(1);
  }
  const now = grounds(RADIUS + 2);
  let [carved, under] = [0, 0];
  now.forEach((g, n) => {
    carved += Math.max(was[n]! - g, 0);
    under += Math.max(Math.min(was[n]!, SEA - DRAFT) - g, 0);
  });
  log(
    `carve at ${hx},${hy},${hz} radius ${RADIUS}: ${carved} cells of ground, ${under.toFixed(0)} under the lake's level; spread over the lake ${(under / area).toFixed(3)} cells`,
  );
  // The level the lake's water reaches over the lake and the cells the carve opened, by their storage curve
  {
    const opened: number[] = [];
    let n = 0;
    for (let y = box[1]; y <= box[4]; y++)
      for (let z = box[2]; z <= box[5]; z++)
        for (let x = box[0]; x <= box[3]; x++) if (solidBefore[n++] && !blocks.solid(x, y, z)) opened.push(y);
    let initial = 0;
    for (let i = 0; i < SPAN * SPAN; i++) if (lake[i]) initial += Math.max(SEA - DRAFT - height[i]!, 0);
    const storage = (level: number) => {
      let held = 0;
      for (let i = 0; i < SPAN * SPAN; i++) if (lake[i]) held += Math.max(level - height[i]!, 0);
      for (const y of opened) held += Math.min(Math.max(level - y, 0), 1);
      return held;
    };
    log(`opened ${opened.length} cells under the lake's level, ${storage(SEA - DRAFT) - initial} of them under it`);
    let [lo, hi] = [SEA - DRAFT - 10, SEA - DRAFT + 1];
    for (let n = 0; n < 50; n++) {
      const mid = (lo + hi) / 2;
      if (storage(mid) < initial + poured) lo = mid;
      else hi = mid;
    }
    log(
      `predicted level ${lo.toFixed(4)}, a drop of ${(SEA - DRAFT - lo).toFixed(4)} (gate ±${(Math.abs(SEA - DRAFT - lo) / 100).toFixed(4)})`,
    );
  }
  let seconds = 2;
  for (let t = 2; t <= AFTER; t += EVERY) {
    while (seconds < t) {
      hold();
      await shot.run(1);
      seconds += 1 / 60;
    }
    status(t, await measure(), before.total);
    if (DUMP.has(t)) await dump(t);
    if (STILLS && [2, 10, 20, 40, 60, 90, 120].includes(t)) await shot.shoot(`drain/${LABEL}/${t}s`);
  }
  // From high over the lake's far side, looking back at it
  if (STILLS) {
    eye.splice(0, 3, hx + 260, SEA + 140, hz + 260);
    for (let n = 0; n < 60; n++) {
      look([hx - 40, SEA, hz - 40]);
      await shot.run(1);
    }
    await shot.shoot(`drain/${LABEL}/far`);
  }
  // Away and back, WALKS times; WALKTILES lists the tiles whose water the walk out changed most
  const WALKS = Number(process.env.WALKS ?? 1);
  for (let walk = 0; walk < WALKS; walk++) {
    const walked = await measure();
    const [walkedWater, walkedFaces] = [fluid.lake?.water ?? 0, fluid.lake?.ledger.faces ?? 0];
    eye.splice(0, 3, hx + AWAY, SEA + 60, hz);
    for (let n = 0; n < 600; n++) {
      look([hx + AWAY + 100, SEA, hz]);
      await shot.run(1);
      if (process.env.WALKTILES && n <= 80) {
        const m = await measure();
        const stepping = new Set(fluid.awakeSlots().map(([bx, bz]) => tileKey(bx, bz)));
        let [readyLoss, waitingLoss, ready, waiting] = [0, 0, 0, 0];
        for (const [key, was] of walked.byTile) {
          const change = (m.byTile.get(key) ?? 0) - was;
          if (Math.abs(change) < 0.01 && !stepping.has(key)) continue;
          if (stepping.has(key)) [readyLoss, ready] = [readyLoss + change, ready + 1];
          else [waitingLoss, waiting] = [waitingLoss + change, waiting + 1];
        }
        log(
          `  away frame ${n}: records ${(m.slotRecords - walked.slotRecords).toFixed(1)} (${m.slotRecords.toFixed(0)}), stepping ${ready} tiles ${readyLoss.toFixed(1)}, not stepping ${waiting} tiles ${waitingLoss.toFixed(1)}; ledger ${(m.ledger - walked.ledger).toFixed(1)}, reservoir ${((fluid.lake?.water ?? 0) - walkedWater).toFixed(1)} faces ${((fluid.lake?.ledger.faces ?? 0) - walkedFaces).toFixed(1)} head ${fluid.lake?.head.toFixed(4)}`,
        );
      }
      if (process.env.WALKTILES && [0, 1, 2, 3, 5, 10, 30, 60].includes(n)) {
        const m = await measure();
        log(
          `  away frame ${n}: ledger ${(m.ledger - walked.ledger).toFixed(1)}, tiles' edge columns ${(m.edges - walked.edges).toFixed(1)} since the walk began, awake ${fluid.pooled.awake}, window at ${terrain.origins[0]!.x},${terrain.origins[0]!.y}`,
        );
      }
    }
    if (process.env.WALKTILES) {
      const m = await measure();
      log(
        `  record floors with water: ${[...m.floors]
          .sort((a, b) => a[0] - b[0])
          .map(([y, w]) => `${y}:${w.toFixed(0)}`)
          .join(' ')}; volume floor ${terrain.floor}`,
      );
    }
    log(`away: awake ${fluid.pooled.awake}, released ${fluid.pooled.released}`);
    const away = await measure();
    status(AFTER + 10 + walk * 20, away, before.total);
    if (process.env.WALKTILES) {
      const changes = [...new Set([...walked.byTile.keys(), ...away.byTile.keys()])].map(
        (key) => [key, (away.byTile.get(key) ?? 0) - (walked.byTile.get(key) ?? 0)] as const,
      );
      changes.sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
      const where = (key: number) => {
        const [bx, bz] = placeOf(key);
        const slot = terrain.poolOf(bx, bz);
        return `${bx},${bz} ${slot >= 0 ? `slot ${slot}` : fluid.lake?.owns(key) ? 'reservoir' : 'record'}`;
      };
      log(
        `walk out by tile: ${changes.length} tiles, sum ${changes.reduce((sum, [, v]) => sum + v, 0).toFixed(1)}, losing ${changes.filter(([, v]) => v < -0.5).length} sum ${changes
          .filter(([, v]) => v < 0)
          .reduce((sum, [, v]) => sum + v, 0)
          .toFixed(1)}, gaining ${changes.filter(([, v]) => v > 0.5).length}`,
      );
      log(
        `  most: ${changes
          .slice(0, 16)
          .map(([key, v]) => `${where(key)} ${v.toFixed(1)} (was ${(walked.byTile.get(key) ?? 0).toFixed(0)})`)
          .join('; ')}`,
      );
    }
    if (STILLS) {
      eye.splice(0, 3, hx + 300, SEA + 120, hz);
      for (let n = 0; n < 120; n++) {
        look([hx - 60, SEA, hz]);
        await shot.run(1);
      }
      await shot.shoot(`drain/${LABEL}/from-away`);
    }
    eye.splice(0, 3, hx - 20, SEA + 50, hz + 0.5);
    for (let n = 0; n < 600; n++) {
      hold();
      await shot.run(1);
    }
    status(AFTER + 20 + walk * 20, await measure(), before.total);
  }
  const settled = Date.now();
  let t = AFTER + 20;
  for (; t < AFTER + 20 + SETTLE && fluid.pooled.awake > 0; t += 10) {
    for (let n = 0; n < 600; n++) {
      hold();
      await shot.run(1);
    }
    status(t + 10, await measure(), before.total);
  }
  if (SETTLE > 0) log(`settle: awake ${fluid.pooled.awake} at ${t}s sim (${((Date.now() - settled) / 1000).toFixed(0)} s wall)`);
  const last = await measure();
  status(t, last, before.total);
  log(last.tilesLine);
  // How the far map draws the lake: each level's cells over it, by kind, and the planes' mean surface
  const waters = (await terrain.maps.read()).slice(WATERS);
  const drawn: string[] = [];
  for (let level = 2; level < LEVELS; level++) {
    const origin = terrain.origins[level]!;
    const cells = new Set<number>();
    for (let i = 0; i < SPAN * SPAN; i++) {
      if (!lake[i]) continue;
      const [cx, cz] = [
        Math.floor((corner[0] + (i % SPAN) - origin.x) / 2 ** level),
        Math.floor((corner[1] + Math.floor(i / SPAN) - origin.y) / 2 ** level),
      ];
      if (cx >= 0 && cz >= 0 && cx < MAP && cz < MAP) cells.add((level * MAP + cz) * MAP + cx);
    }
    let [planes, pools, sum] = [0, 0, 0];
    for (const cell of cells) {
      const word = waters[cell]!;
      if ((word & 3) === 1) {
        planes++;
        sum += (word >>> 10) / 1024;
      } else if ((word & 3) === 2) pools++;
    }
    drawn.push(`L${level} ${cells.size} cells: plane ${planes} at ${(sum / Math.max(planes, 1)).toFixed(3)}, pool ${pools}`);
  }
  log(`far map: ${drawn.join('; ')}`);
  if (STILLS) await shot.shoot(`drain/${LABEL}/back`);
  writeFileSync(new URL('report.txt', DIR), `${lines.join('\n')}\n`);
  staging.destroy();
  spaced.destroy();
  pooled.destroy();
  records.destroy();
  shot.destroy();
}, 1_800_000);
