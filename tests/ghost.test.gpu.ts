import { cameras, frames, passes } from '@typegpu/kit';
import { offscreenSurface } from '@typegpu/kit/testing';
import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { d, std } from 'typegpu';
import { expect, it } from 'vitest';
import { mat4 } from 'wgpu-matrix';
import * as brushesOf from '../src/tools/brushes.ts';
import { BRUSHES, type Edit, type Tick } from '../src/tools/brushes.ts';
import { Kind, STOREYS, VOLUME } from '../src/world/cells.ts';
import * as ghostOf from '../src/tools/ghost.ts';
import { faceNear, generated, height, landOf, POOL, spaceOf, worldBlocks } from './brushworld.ts';
import { laidFaces, sheetFaces } from './ghostref.ts';

/**
 * The ghost the GPU builds from a plan against the CPU's, frozen in `ghostref.ts`, as sets of
 * faces, for every ghosted brush both ways at fixed spots of the brushes' test world: in the
 * volume, by walls, a grown tree and the player, under a deck, over a pool and past the volume on
 * the maps; and for a frame's sequence of ticks on the land a stroke already changed.
 */
const MAPPED = { from: -128, side: 512 };

/**
 * The brushes' test world on the GPU as the ghost reads it, the volume's `cells` and past it the
 * land to `tops`; `upload` sends the volume again after the blocks change.
 */
async function world(tops = height, cells = generated()) {
  const root = await gpuRoot();
  const blocks = worldBlocks(tops, cells);
  const bytes = new Uint8Array(VOLUME * VOLUME * STOREYS);
  const volume = root.createBuffer(d.arrayOf(d.u32, bytes.length / 4)).$usage('storage');
  const upload = () => {
    for (let y = 0; y < STOREYS; y++)
      for (let z = 0; z < VOLUME; z++) for (let x = 0; x < VOLUME; x++) bytes[x + VOLUME * (z + VOLUME * y)] = blocks.get(x, y, z);
    root.device.queue.writeBuffer(root.unwrap(volume), 0, bytes);
  };
  upload();
  const mappedTops = new Int32Array(MAPPED.side ** 2);
  for (let z = 0; z < MAPPED.side; z++)
    for (let x = 0; x < MAPPED.side; x++) mappedTops[x + MAPPED.side * z] = tops(x + MAPPED.from, z + MAPPED.from);
  const mapped = root.createBuffer(d.arrayOf(d.i32, mappedTops.length)).$usage('storage');
  root.device.queue.writeBuffer(root.unwrap(mapped), 0, mappedTops);
  const [voxels, heights] = [volume.as('readonly'), mapped.as('readonly')];
  const kindAt = (x: number, y: number, z: number) => {
    'use gpu';
    const cell = d.u32(x + VOLUME * (z + VOLUME * y));
    return (voxels.$[cell >>> 2] >>> ((cell & 3) * 8)) & 0xff;
  };
  const topOf = (xz: d.v2i) => {
    'use gpu';
    const at = xz - MAPPED.from;
    if (at.x < 0 || at.y < 0 || at.x >= MAPPED.side || at.y >= MAPPED.side) return d.i32(ghostOf.NONE);
    return heights.$[d.u32(at.x + MAPPED.side * at.y)];
  };
  const ground: ghostOf.Ground = {
    origin: () => {
      'use gpu';
      return d.vec3i();
    },
    voxel: (local) => {
      'use gpu';
      return kindAt(local.x, local.y, local.z);
    },
    top: (xz) => {
      'use gpu';
      return topOf(xz);
    },
    surface: (xz) => {
      'use gpu';
      if ((((xz.x >> 3) + (xz.y >> 3)) & 1) === 1) return d.i32(Kind.grass);
      return d.i32(Kind.sand);
    },
    // As `spaceOf` gives it on the CPU
    space: (xz, y) => {
      'use gpu';
      let water = d.f32(0);
      if (xz.x >= POOL.x0 && xz.x < POOL.x1 && xz.y >= POOL.z0 && xz.y < POOL.z1) water = POOL.depth;
      let floor = d.i32(std.floor(y));
      if (xz.x >= 0 && xz.y >= 0 && xz.x < VOLUME && xz.y < VOLUME) {
        if (floor >= 0 && floor < STOREYS && kindAt(xz.x, floor, xz.y) !== Kind.air) return d.vec3f(0, 0, -1);
        floor = std.min(floor, STOREYS);
        while (floor > 0 && kindAt(xz.x, floor - 1, xz.y) === Kind.air) floor--;
        return d.vec3f(d.f32(floor), water, 0);
      }
      floor = topOf(xz);
      if (floor === ghostOf.NONE || d.f32(floor) > y) return d.vec3f(0, 0, -1);
      return d.vec3f(d.f32(floor), water, 0);
    },
    tiles: 0,
    tileOf: () => {
      'use gpu';
      return d.vec3i();
    },
    farSpace: () => {
      'use gpu';
      return d.vec3f(0, 0, -2);
    },
  };
  const land = landOf(blocks, undefined, ground);
  const ghost = ghostOf.create(root, ground);
  return { root, blocks, land, ground, ghost, upload, destroy: () => [ghost, volume, mapped].forEach((made) => made.destroy()) };
}

/** The faces of the ghost a plan builds, read back. */
async function facesOf({ root, ghost }: Awaited<ReturnType<typeof world>>, plan: ghostOf.Plan) {
  ghost.plan(plan);
  const encoder = root.createCommandEncoder();
  ghost.record(encoder);
  encoder.submit();
  return (await ghost.read()).map(([x, y, z, w]) => `${x},${y},${z},${w}`);
}

/** How the faces drawn differ from those expected: missing and extra, a face drawn twice extra. */
function compared(expected: readonly string[], drawn: readonly string[]) {
  const [want, got] = [new Set(expected), new Set(drawn)];
  return {
    missing: expected.filter((face) => !got.has(face)).length,
    extra: drawn.filter((face) => !want.has(face)).length + drawn.length - got.size,
  };
}

it('builds the ghost the CPU laid, face for face', async () => {
  const made = await world();
  const { land } = made;
  const at = {
    terrace: faceNear(land, 2, 50, 60),
    wall: faceNear(land, 0, 59, 30),
    tree: faceNear(land, 2, 20, 20),
    player: faceNear(land, 2, 64, 64),
    deck: faceNear(land, 3, 100, 30),
    pool: faceNear(land, 2, 35, 66),
    maps: faceNear(land, 2, 180, 60),
  };
  const spots = {
    sphere: ['terrace', 'wall', 'tree', 'player', 'deck', 'maps'],
    water: ['terrace', 'pool', 'deck', 'maps'],
  } as const;
  const rows: string[] = [];
  for (const [brush, names] of Object.entries(spots)) {
    for (const name of names) {
      for (const radius of [8, 16, 48]) {
        for (const inverse of [true, false]) {
          const tick: Tick = { brush, target: at[name], radius, strength: 1, inverse, kind: Kind.stone, times: 1 };
          const expected = (brush === 'water' ? sheetFaces(tick, spaceOf(made.blocks)) : laidFaces(tick, land)).sort();
          const { missing, extra } = compared(expected, await facesOf(made, brushesOf.planOf([tick], land.player())));
          rows.push(
            `${brush} ${name} r${radius} ${inverse ? 'inverse' : 'forward'}: ${expected.length} faces, ${missing} missing, ${extra} extra`,
          );
        }
      }
    }
  }
  expect(rows).toEqual(rows.map((row) => row.replace(/\d+ missing, \d+ extra/, '0 missing, 0 extra')));
  // Every brush shows faces at every spot one way or the other
  const shown = new Set(rows.filter((row) => !/ 0 faces/.test(row)).map((row) => row.split(' r')[0]));
  expect(
    Object.entries(spots)
      .flatMap(([brush, names]) => names.map((name) => `${brush} ${name}`))
      .filter((spot) => !shown.has(spot)),
  ).toEqual([]);
  made.destroy();
}, 300_000);

it("builds a frame's ticks on the land a held stroke changed, as they go in", async () => {
  const made = await world();
  const { blocks, land, upload } = made;
  const at = { terrace: faceNear(land, 2, 50, 60), wall: faceNear(land, 0, 59, 30) };
  // Both ways: three ticks the stroke laid, each in the land before the next, then a frame's four spaced along its way
  const cases = (['terrace', 'wall'] as const).flatMap((name) => [true, false].map((inverse) => ({ name, inverse })));
  const rows: string[] = [];
  for (const { name, inverse } of cases) {
    const start = at[name];
    const tickAt = (step: number): Tick => {
      const target = { ...start };
      if (start.nx) target.z += step;
      else target.x += step;
      return { brush: 'sphere', target, radius: 8, strength: 1, inverse, kind: Kind.stone, times: 1 };
    };
    const { shapes } = BRUSHES.find((each) => each.name === 'sphere')!;
    const stroke: Edit = { land };
    for (const step of [0, 1, 2]) {
      blocks.stamp(shapes(tickAt(step), stroke));
      blocks.work();
    }
    upload();
    const sequence = [4, 6, 8, 10].map(tickAt);
    const drawn = await facesOf(made, brushesOf.planOf(sequence, land.player()));
    const expected = laidFaces(sequence, land);
    const { missing, extra } = compared(expected, drawn);
    rows.push(`sphere ${name} ${inverse ? 'inverse' : 'forward'}: ${expected.length} faces, ${missing} missing, ${extra} extra`);
  }
  expect(rows).toEqual(rows.map((row) => row.replace(/\d+ missing, \d+ extra/, '0 missing, 0 extra')));
  expect(rows.filter((row) => / 0 faces/.test(row))).toEqual([]);
  made.destroy();
}, 300_000);

/** The faces a tick's ghost shows, listed from its columns' records, against those the CPU laid. */
async function complete(made: Awaited<ReturnType<typeof world>>, tick: Tick) {
  const expected = laidFaces(tick, made.land);
  return { faces: expected.length, ...compared(expected, await facesOf(made, brushesOf.planOf([tick], made.land.player()))) };
}

it('shows every face of a carve through stone on every other storey', async () => {
  // Stone on every other storey through a cube about the carve
  const cells = generated();
  for (let y = 12; y < 109; y++)
    for (let z = 16; z < 113; z++)
      for (let x = 16; x < 113; x++) cells[x + VOLUME * (z + VOLUME * y)] = y % 2 === 0 ? Kind.stone : Kind.air;
  const made = await world(height, cells);
  const tick: Tick = {
    brush: 'sphere',
    target: { x: 64, y: 59, z: 64, nx: 0, ny: 1, nz: 0 },
    radius: 48,
    strength: 1,
    inverse: true,
    kind: Kind.stone,
    times: 1,
  };
  expect(await complete(made, tick)).toEqual({ faces: 477_398, missing: 0, extra: 0 });
  made.destroy();
}, 300_000);

it('lists every face of carves whose records meet at the end of the list, run after run', async () => {
  // Stone on every other storey, carved by balls whose faces pass the list's room a little, so
  // many records take room as the list fills: none may land past its count or be lost
  const cells = generated();
  for (let y = 12; y < 109; y++)
    for (let z = 16; z < 113; z++)
      for (let x = 16; x < 113; x++) cells[x + VOLUME * (z + VOLUME * y)] = y % 2 === 0 ? Kind.stone : Kind.air;
  const made = await world(height, cells);
  const rows: string[] = [];
  for (const [x, y, z, radius] of [
    [64, 59, 64, 34],
    [60, 61, 66, 36],
    [66, 58, 62, 38],
    [63, 60, 63, 40],
  ] as const) {
    const tick: Tick = {
      brush: 'sphere',
      target: { x, y, z, nx: 0, ny: 1, nz: 0 },
      radius,
      strength: 1,
      inverse: true,
      kind: Kind.stone,
      times: 1,
    };
    const expected = laidFaces(tick, made.land);
    const plan = brushesOf.planOf([tick], made.land.player());
    for (let run = 0; run < 4; run++) {
      const drawn = await facesOf(made, plan);
      const { faces, walked } = await made.ghost.drawn();
      rows.push(
        `r${radius} at ${x},${y},${z} run ${run}: ${expected.length} faces, ${faces} listed, ${walked} records, ${JSON.stringify(compared(expected, drawn))}`,
      );
    }
  }
  // Every carve has more faces than the list holds
  expect(rows.filter((row) => Number(row.split(': ')[1]!.split(' ')[0]) <= ghostOf.FACES)).toEqual([]);
  expect(rows).toEqual(rows.map((row) => row.replace(/\{.*\}/, '{"missing":0,"extra":0}')));
  made.destroy();
}, 300_000);

/** The ghost a plan builds, drawn from `eye` towards `at` into a picture 256 pixels square: each pixel's coverage, its alpha. */
async function pictureOf(
  root: Awaited<ReturnType<typeof world>>['root'],
  ghost: ReturnType<typeof ghostOf.create>,
  plan: ghostOf.Plan,
  eye: readonly number[],
  at: readonly number[],
) {
  const side = 256;
  const surface = offscreenSurface(root, { width: side, height: side, format: 'rgba8unorm' });
  const camera = cameras.custom(root);
  camera.write(mat4.lookAt(eye, at, [0, 1, 0]), mat4.perspective(1, 1, 0.05, 500));
  const overlay = passes.create(root, surface).pipe(camera.inject());
  const drawn = overlay.add(ghost.drawing);
  await drawn.initAsync();
  ghost.plan(plan);
  const loop = frames.create(root, (frame) => {
    ghost.record(frame);
    overlay.record(frame, [drawn], { clear: true });
  });
  loop.run(0);
  const copy = root.device.createBuffer({ size: side * side * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const encoder = root.device.createCommandEncoder();
  encoder.copyTextureToBuffer({ texture: surface.texture }, { buffer: copy, bytesPerRow: side * 4 }, [side, side]);
  root.device.queue.submit([encoder.finish()]);
  await copy.mapAsync(GPUMapMode.READ);
  const alpha = new Uint8Array(copy.getMappedRange()).filter((_, n) => n % 4 === 3);
  copy.unmap();
  [copy, surface, overlay].forEach((made) => made.destroy());
  loop.destroy();
  return alpha;
}

it('walks a column to the picture its listed faces draw', async () => {
  // Each plan drawn twice: its faces listed, then every record walked by a ghost whose list takes none
  const made = await world();
  const walker = ghostOf.create(made.root, made.ground, 0);
  const { land } = made;
  const rows: string[] = [];
  const views = {
    add: [faceNear(land, 2, 50, 60), [44.5, 52, 52.5]],
    carve: [faceNear(land, 0, 59, 30), [52.5, 44, 24.5]],
    grazing: [faceNear(land, 2, 50, 60), [30.5, 41.2, 60.5]],
  } as const;
  for (const [name, [target, eye]] of Object.entries(views)) {
    const tick: Tick = { brush: 'sphere', target, radius: 6, strength: 1, inverse: name === 'carve', kind: Kind.stone, times: 1 };
    const plan = brushesOf.planOf([tick], land.player());
    const listed = await pictureOf(made.root, made.ghost, plan, eye, [target.x + 0.5, target.y + 0.5, target.z + 0.5]);
    const listedFaces = (await made.ghost.drawn()).faces;
    const walked = await pictureOf(made.root, walker, plan, eye, [target.x + 0.5, target.y + 0.5, target.z + 0.5]);
    const off = listed.map((a, n) => Math.abs(a - walked[n]!));
    const drawn = listed.filter((a) => a > 0).length;
    // Past the outlines' smoothing, where the list's `fwidth` and the walk's own derivatives differ by a few levels
    const apart = off.filter((d) => d > 8).length;
    rows.push(`${name}: ${listedFaces} faces listed, ${drawn} pixels drawn, ${apart * 200 < drawn ? 'the same' : `${apart} apart`}`);
  }
  expect(rows).toEqual(rows.map((row) => row.replace(/, [^,]*$/, ', the same')));
  expect(rows.filter((row) => / 0 pixels drawn/.test(row))).toEqual([]);
  walker.destroy();
  made.destroy();
}, 120_000);
