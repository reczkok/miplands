import { frames } from '@typegpu/kit';
import { offscreenSurface, recordingRoot } from '@typegpu/kit/testing';
import { expect, it } from 'vitest';
import * as blocksOf from '../src/blocks.ts';
import { Kind, STOREYS, VOLUME } from '../src/cells.ts';
import * as editorOf from '../src/editor.ts';
import { createScene } from '../src/scene.ts';
import * as terrainOf from '../src/terrain.ts';

it('creates no GPU objects in a steady frame, nor in one that rebuilds the land', async () => {
  const { root, log } = recordingRoot();
  const surface = offscreenSurface(root, { width: 64, height: 36, format: 'bgra8unorm' });
  const loam = await createScene(root, surface);
  const loop = frames.create(root, (frame) => loam.frame(frame));
  let frame = 0;
  /** Runs frames, and returns how many dispatches they recorded. */
  const run = (count: number) => {
    const from = log.events.length;
    for (let n = 0; n < count; n++) loop.run(frame++ / 60);
    return log.events.slice(from).filter((event) => event === 'dispatch').length;
  };

  /** Moves far enough that every level follows, and changes a cell there. */
  const leave = () => {
    loam.player.position[0] += 600;
    const [x, , z] = loam.player.position.map(Math.floor) as [number, number, number];
    loam.put(x, 60, z, Kind.lamp);
  };

  // A mesh pool compiles its own kernel as each shape goes in, while loading: the Cinderknolls'
  // box, the wisps' core and ring, and the birds' box; and noise's 2D gradients fill their cache
  expect(log.blocking).toBe(5);
  run(4);
  // A readback makes each of its staging buffers at its first copy into it, so three rebuilds
  // go by before the mirror's and the face counts' rings are whole. The first night makes one
  // bind group more.
  for (let n = 0; n < 3; n++) {
    leave();
    run(4);
  }
  loam.day.hour = 23;
  run(30);
  const before = log.counts();
  const submitted = log.submissions;
  const steady = run(30); // long enough to bake the sky again
  expect(log.counts()).toEqual(before);
  expect(log.submissions).toBe(submitted + 30);

  leave();
  loam.day.skip();
  expect(run(30)).toBeGreaterThan(steady);
  expect(log.counts()).toEqual(before);
  expect(log.blocking).toBe(5);
  loam.destroy();
});

it('creates nothing and waits on nothing while it flies fast over new land', async () => {
  const { root, log } = recordingRoot();
  const surface = offscreenSurface(root, { width: 64, height: 36, format: 'bgra8unorm' });
  const loam = await createScene(root, surface);
  const loop = frames.create(root, (frame) => loam.frame(frame));
  let frame = 0;
  const run = (count: number) => {
    for (let n = 0; n < count; n++) loop.run(frame++ / 60);
  };
  run(4);
  // Whole readback rings, as above
  for (let n = 0; n < 3; n++) {
    loam.player.position[0] += 600;
    run(4);
  }
  // The recording root reads nothing back: an empty volume lets the frame run its updates, and
  // the eye is placed over the land by hand
  const [x, , z] = loam.player.position.map(Math.floor) as [number, number, number];
  loam.blocks.adopt(new Uint8Array(VOLUME * VOLUME * STOREYS), x - VOLUME / 2, 0, z - VOLUME / 2);
  loam.toggleFlight();
  const flight = loam.flight!;
  flight.position[1] = 120;
  flight.hold('forward', true);
  flight.hold('fast', true);
  // Each particle system makes its spawn's bind group at its first burst, which comes at random
  // in play: burst all five once
  const at = [flight.position[0], 120, flight.position[2]];
  loam.effects.blast(at, 4, [Kind.stone]);
  loam.effects.steam(at);
  loam.effects.caught(at, at, [1, 0, 0]);
  run(30);
  const counts = log.counts();
  const { pipelines, blocking } = log;
  const [fromX, , fromZ] = flight.position;
  run(150);
  expect(Math.hypot(flight.position[0] - fromX, flight.position[2] - fromZ)).toBeGreaterThan(400);
  expect(log.counts()).toEqual(counts);
  expect([log.pipelines, log.blocking]).toEqual([pipelines, blocking]);
  loam.destroy();
});

it("relists the rings over the coarser maps when an edit patches level 0's", () => {
  const { root } = recordingRoot();
  const blocks = blocksOf.create();
  const terrain = terrainOf.create(root, (editing) => editorOf.create(root, blocks, editing));
  const stale: number[] = [];
  const loop = frames.create(root, (frame) => {
    stale.push(terrain.record(frame, 0.5, 60, 0.5).stale);
  });
  loop.run(0);
  loop.run(1 / 60);
  expect(stale[1]).toBe(0);
  blocks.set(2, 50, 3, Kind.stone);
  loop.run(2 / 60);
  // The volume, and the rings of levels 0 to 3, which slide to the coarser maps
  expect(stale[2]).toBe(0b11111);
  terrain.destroy();
});
