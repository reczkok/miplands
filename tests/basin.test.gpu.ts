import { writeFileSync } from 'node:fs';
import { frames } from '@typegpu/kit';
import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { d } from 'typegpu';
import { expect, it } from 'vitest';
import { answerOf, create, settledOf, State } from '../src/tools/basin.ts';
import { Kind, VOLUME } from '../src/world/cells.ts';
import { landed } from './shoot.ts';

const WIDTH = 256;

it('finds a sealed basin past 16,384, records all its sheets in frame one, and finds a spill', async () => {
  const root = await gpuRoot();
  const fixture = root.createUniform(d.u32, 0);
  const water = root.createUniform(d.f32, 0);
  const sleeping = root.createUniform(d.u32, 0);
  const faces = root.createBuffer(d.arrayOf(d.vec4f, 2 * WIDTH * WIDTH)).$usage('storage');
  const corner = () => {
    'use gpu';
    return d.vec2i(-64, -64);
  };
  const basin = create(root, {
    side: WIDTH,
    tiles: 256,
    corner,
    origin: () => [-64, -64],
    revision: () => '',
    window: () => { 'use gpu'; return d.vec2i(); },
    floor: (at) => {
      'use gpu';
      if (fixture.$ === 1 && at.y === 3 && at.x <= 131) return d.i32(5);
      if (fixture.$ === 2) {
        const local = at + 64;
        if (local.x < 1 || local.x > 254 || local.y < 1 || local.y > 253) return d.i32(-1);
        if (local.y % 2 !== 0) return d.i32(5);
        return local.x === (local.y % 4 === 2 ? 254 : 1) ? d.i32(5) : d.i32(-1);
      }
      if (at.x < 0 || at.x >= 144 || at.y < 0 || at.y >= 128) return d.i32(-1);
      return d.i32(5);
    },
    missing: () => { 'use gpu'; return true; },
    near: () => { 'use gpu'; return d.vec3f(5, water.$, 0); },
    tile: (index) => {
      'use gpu';
      const x = d.i32(index % 16) - 4;
      const z = d.i32(index >>> 4) - 4;
      const live = x >= 0 && x < 8 && z >= 0 && z < 8;
      return d.vec3i(x, z, live || sleeping.$ !== 0 ? 0 : 1);
    },
    far: () => { 'use gpu'; return d.vec3f(5, water.$, 0); },
    cold: () => { 'use gpu'; return d.vec3f(5, water.$, 0); },
    nearOutlet: () => { 'use gpu'; return false; },
    farOutlet: () => { 'use gpu'; return false; },
  }, faces.as('mutable'), 7);
  await basin.initAsync();
  let ticket = 1;
  let mode = '';
  const active = [{ slot: 1, corner: [-64, -64], level: 8 }] as const;
  const loop = frames.create(root, (frame) => {
    if (mode === 'keep') basin.record(frame, undefined, false, active, [1], 0);
    else if (mode === 'sample') basin.record(frame, { x: 3, z: 3, level: 7, ticket }, true, active, undefined, ticket);
    else basin.record(frame, { x: 2, z: 3, level: 8, ticket }, true, [], undefined, 0);
  });
  try {
    loop.run(0);
    const first = await basin.draws.read();
    const packet = basin.read();
    expect(first.instanceCount).toBe(36864);
    expect(packet && answerOf(packet)).toMatchObject({ state: State.closed, count: 18432 });
    mode = 'keep';
    loop.run(1 / 60);
    water.write(2.75);
    mode = 'sample';
    ticket = 2;
    loop.run(2 / 60);
    await basin.draws.read();
    const sampled = basin.read()!;
    expect(answerOf(sampled).components[0]?.replaces).toBe(2);
    expect(settledOf(sampled).max[1]).toBe(0.25);
    sleeping.write(1);
    ticket = 3;
    loop.run(3 / 60);
    await basin.draws.read();
    const coldSample = basin.read()!;
    expect(settledOf(coldSample).max[1]).toBe(0.25);
    expect(answerOf(coldSample).state & State.cold).toBeTruthy();
    sleeping.write(0);
    fixture.write(1);
    mode = '';
    ticket = 4;
    loop.run(4 / 60);
    const next = await basin.draws.read();
    expect(next.instanceCount).toBe(0);
    expect(answerOf(basin.read()!).state & State.open).toBeTruthy();
    fixture.write(2);
    const times: number[] = [];
    for (let n = 0; n < 21; n++) {
      ticket++;
      const began = performance.now();
      loop.run((n + 5) / 60);
      await root.device.queue.onSubmittedWorkDone();
      if (n > 0) times.push(performance.now() - began);
    }
    const path = answerOf(basin.read()!);
    expect(path).toMatchObject({ state: State.closed, count: 127 * 254 + 126 });
    if (process.env.BASIN_TIMING) writeFileSync(process.env.BASIN_TIMING, JSON.stringify(times));
  } finally {
    loop.destroy();
    basin.destroy();
    faces.destroy();
    root.destroy();
  }
});

it('starts a fill in a live 136 × 136 room', async () => {
  const shot = await landed(160, 90);
  try {
    const { scene } = shot;
    const { player, blocks, brushes } = scene;
    if (!player.flying) player.toggleFlying();
    const [x0, , z0] = blocks.corner;
    const ox = x0 + VOLUME / 2;
    const oz = z0 + VOLUME / 2;
    const r = 68;
    let ground = -Infinity;
    for (let z = oz - r - 1; z <= oz + r; z++) for (let x = ox - r - 1; x <= ox + r; x++) ground = Math.max(ground, blocks.top(x, z) ?? blocks.ground(x, z));
    const floor = ground + 4;
    for (let z = oz - r - 1; z <= oz + r; z++) for (let x = ox - r - 1; x <= ox + r; x++) {
      scene.put(x, floor - 1, z, Kind.stone);
      if (x === ox - r - 1 || x === ox + r || z === oz - r - 1 || z === oz + r) for (let y = floor; y < floor + 4; y++) scene.put(x, y, z, Kind.stone);
    }
    player.position.splice(0, 3, ox + 0.5, floor + 5.5, oz + 0.5);
    player.velocity.fill(0);
    player.face(0, Math.atan2(floor + 1.5 - player.eye[1]!, r + 1));
    brushes.toggle();
    brushes.choose('fill');
    for (let n = 0; n < 180 && brushes.aimed.columns !== 136 * 136; n++) await shot.run(1);
    expect(brushes.aimed.columns, brushes.describe()).toBe(136 * 136);
    const target = { ...brushes.target };
    brushes.apply({ brush: 'fill', target, radius: 24, strength: 1, inverse: false, kind: Kind.stone });
    for (let n = 0; n < 20 && brushes.filling === 0; n++) await shot.run(1);
    expect(brushes.filling).toBe(1);
  } finally { shot.destroy(); }
});
