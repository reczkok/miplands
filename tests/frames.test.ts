import { frames } from '@typegpu/kit';
import { offscreenSurface, recordingRoot } from '@typegpu/kit/testing';
import { expect, it, onTestFinished } from 'vitest';
import * as blocksOf from '../src/blocks.ts';
import { Kind, STOREYS, VOLUME } from '../src/cells.ts';
import * as editorOf from '../src/editor.ts';
import { createScene, QUALITY, type Options } from '../src/scene.ts';
import * as terrainOf from '../src/terrain.ts';
import { settled } from '../src/rows.ts';

async function recordedScene(options?: Options) {
  const { root, log } = recordingRoot();
  const surface = offscreenSurface(root, { width: 64, height: 36, format: 'bgra8unorm' });
  const loam = await createScene(root, surface, options);
  await settled(loam.rows);
  const loop = frames.create(root, (frame) => loam.frame(frame));
  let frame = 0;
  /** Runs frames, and returns how many dispatches they recorded. */
  const run = (count: number) => {
    const from = log.events.length;
    for (let n = 0; n < count; n++) loop.run(frame++ / 60);
    return log.events.slice(from).filter((event) => event === 'dispatch').length;
  };
  onTestFinished(() => {
    loop.destroy();
    loam.destroy();
    surface.destroy();
    root.destroy();
  });
  return { loam, log, run };
}

// Each readback makes its staging buffers on first use. Three rebuilds warm both rings.
function warmRings({ loam, run }: Awaited<ReturnType<typeof recordedScene>>, edit?: () => void) {
  run(4);
  for (let n = 0; n < 3; n++) {
    loam.player.position[0] += 600;
    edit?.();
    run(4);
  }
}

it('creates no GPU objects in a steady frame, nor in one that rebuilds the land', async () => {
  const scene = await recordedScene();
  const { loam, log, run } = scene;
  const edit = () => {
    const [x, , z] = loam.player.position.map(Math.floor) as [number, number, number];
    loam.put(x, 60, z, Kind.lamp);
  };

  // A mesh pool compiles its own kernel as each shape goes in, while loading: the stilts' box and
  // ring, the wisps' core and ring and the box the birds, the clouds and the mushroom share; and
  // noise's 2D gradients fill their cache, the land's and the caustics'
  expect(log.blocking).toBe(7);
  warmRings(scene, edit);
  // The first night makes one bind group more
  loam.day.hour = 23;
  run(30);
  const before = log.counts();
  const submitted = log.submissions;
  const steady = run(30); // long enough to bake the sky again
  expect(log.counts()).toEqual(before);
  expect(log.submissions).toBe(submitted + 30);

  loam.player.position[0] += 600;
  edit();
  loam.day.skip();
  expect(run(30)).toBeGreaterThan(steady);
  expect(log.counts()).toEqual(before);
  expect(log.blocking).toBe(7);
});

it('creates nothing and waits on nothing while it flies fast over new land', async () => {
  const scene = await recordedScene();
  const { loam, log, run } = scene;
  warmRings(scene);
  // The recording root reads nothing back: an empty volume lets the frame run its updates, and
  // the eye is placed over the land by hand
  const [x, , z] = loam.player.position.map(Math.floor) as [number, number, number];
  loam.blocks.adopt(new Uint8Array(VOLUME * VOLUME * STOREYS), x - VOLUME / 2, 0, z - VOLUME / 2);
  const { player } = loam;
  player.toggleFlying();
  player.position[1] = 120;
  player.keys.add('KeyW').add('AltLeft');
  // Each particle system makes its spawn's bind group at its first burst, which comes at random
  // in play: burst all five once
  const at = [player.position[0], 120, player.position[2]];
  loam.effects.blast(at, 4, [Kind.stone]);
  loam.effects.steam(at);
  loam.effects.caught(at, at, [1, 0, 0]);
  run(30);
  const counts = log.counts();
  const { pipelines, blocking } = log;
  const [fromX, , fromZ] = player.position;
  run(150);
  expect(Math.hypot(player.position[0] - fromX, player.position[2] - fromZ)).toBeGreaterThan(400);
  expect(log.counts()).toEqual(counts);
  expect([log.pipelines, log.blocking]).toEqual([pipelines, blocking]);
});

it('changes Medium’s flight viewport without creating GPU objects', async () => {
  // The recording root copies no buffers into textures, as the clouds' field scrolls
  const scene = await recordedScene({ ...QUALITY.medium, clouds: false });
  const { loam, log, run } = scene;
  warmRings(scene);
  const { player, screen, blocks } = loam;
  const [x, , z] = player.position.map(Math.floor) as [number, number, number];
  blocks.adopt(new Uint8Array(VOLUME * VOLUME * STOREYS), x - VOLUME / 2, 0, z - VOLUME / 2);
  // Hold the camera still so this isolates viewport changes from streaming work.
  player.update = () => {};
  const region = screen.regions.hdr;
  const drawn = () => [region.width, region.height];
  player.openWings([400, 0, 0]);
  run(24);
  expect(drawn()).toEqual([43, 24]);
  player.toggleFlying();
  player.velocity[0] = 310;
  run(24);
  expect(drawn()).toEqual([43, 24]);
  const before = log.counts();
  const { pipelines, blocking } = log;
  const submitted = log.submissions;

  player.velocity[0] = 350;
  run(9);
  expect(region.width).toBeLessThan(43);
  expect(region.width).toBeGreaterThan(33);
  run(15);
  expect(drawn()).toEqual([33, 18]);
  player.velocity[0] = 310;
  run(24);
  expect(drawn()).toEqual([33, 18]);
  player.velocity[0] = 280;
  run(24);
  expect(drawn()).toEqual([43, 24]);
  player.openWings([400, 0, 0]);
  run(24);
  expect(drawn()).toEqual([43, 24]);
  expect(log.counts()).toEqual(before);
  expect([log.pipelines, log.blocking]).toEqual([pipelines, blocking]);
  expect(log.submissions).toBe(submitted + 96);
});

it("relists the tiles under the lays when an edit patches level 0's, once the laying has compiled", async () => {
  const { root } = recordingRoot();
  const blocks = blocksOf.create();
  const terrain = terrainOf.create(root, (editing) => editorOf.create(root, blocks, editing));
  const records: { stale: number; patched: boolean; touched: number[] }[] = [];
  const loop = frames.create(root, (frame) => {
    const { stale, patched, touched } = terrain.record(frame, 0.5, 60, 0.5);
    records.push({ stale, patched, touched: [...touched] });
  });
  loop.run(0);
  loop.run(1 / 60);
  expect(records[1]!.stale).toBe(0);
  blocks.place([[2, 50, 3, Kind.stone]]);
  blocks.work();
  loop.run(2 / 60);
  // Until the laying compiles, the edit goes into the volume alone
  expect(records[2]!.stale).toBe(0b1);
  await terrain.later();
  loop.run(3 / 60);
  // Then the patch lists no ring again whole, but the tiles of level 0's ring the lays laid over
  const { stale, patched, touched } = records[3]!;
  expect([stale & 0b11110, patched]).toEqual([0, true]);
  expect(touched[2]! > touched[0]! && touched[3]! > touched[1]!).toBe(true);
  terrain.destroy();
});

it('records the brush ghost only while brush mode shows it', async () => {
  const scene = await recordedScene();
  const { loam, log, run } = scene;
  warmRings(scene);
  const { player, blocks, brushes } = loam;
  // The recording root reads nothing back: a floor of stone under the eye for the aim to land on
  const [x, , z] = player.position.map(Math.floor) as [number, number, number];
  const cells = new Uint8Array(VOLUME * VOLUME * STOREYS).fill(Kind.stone, 0, VOLUME * VOLUME * 20);
  blocks.adopt(cells, x - VOLUME / 2, 0, z - VOLUME / 2);
  player.update = () => {};
  player.position.splice(0, 3, x + 0.5, 40, z + 0.5);
  loam.freezeHour();
  /** The passes, draws and dispatches every one of twelve frames records, by kind, which leaves out work some frames do. */
  const recorded = () => {
    const tallies = Array.from({ length: 12 }, () => {
      const from = log.events.length;
      run(1);
      const tally: Record<string, number> = {};
      for (const event of log.events.slice(from)) tally[event] = (tally[event] ?? 0) + 1;
      return tally;
    });
    const kinds = new Set(tallies.flatMap((tally) => Object.keys(tally)));
    return Object.fromEntries([...kinds].map((kind) => [kind, Math.min(...tallies.map((tally) => tally[kind] ?? 0))]));
  };
  const more = (then: Record<string, number>, now: Record<string, number>) =>
    Object.fromEntries(Object.keys({ ...then, ...now }).flatMap((kind) => ((now[kind] ?? 0) !== (then[kind] ?? 0) ? [[kind, (now[kind] ?? 0) - (then[kind] ?? 0)]] : [])));
  const down = () => player.face(0, -Math.PI / 2 + 0.01);
  down();
  run(4);
  const off = recorded();
  brushes.toggle();
  brushes.choose('raise');
  player.face(0, Math.PI / 2 - 0.01);
  run(2);
  const aimless = recorded();
  down();
  run(2);
  const live = recorded();
  // Off, nothing of brush mode; aimed at the sky, the ring alone; at the land, the ghost's pass and draw too
  expect(more(off, aimless)).toEqual({ draw: 1 });
  expect(more(aimless, live)).toEqual({ 'begin-compute': 1, dispatch: 6, 'end-compute': 1, 'draw-indirect': 2 });
  // A tick still going in keeps the ghost as it was, drawn but not built again, and the stroke's next
  // ticks, a new stroke's too, wait on it; once in, they come folded into one
  brushes.press(false);
  for (const tick of brushes.ticks(1 / 20, Kind.stone)) brushes.apply(tick);
  const work = blocks.work;
  blocks.work = () => {};
  expect(more(live, recorded())).toEqual({ 'begin-compute': -1, dispatch: -6, 'end-compute': -1 });
  expect(brushes.ticks(1, Kind.stone)).toEqual([]);
  brushes.lift();
  brushes.press(false);
  expect([brushes.ticks(1, Kind.stone), more(live, recorded())]).toEqual([[], { 'begin-compute': -1, dispatch: -6, 'end-compute': -1 }]);
  blocks.work = work;
  // The tick, held from its admission while the work stood still, asks it in a frame and goes in
  // in the next, the water answering in between
  run(1);
  await Promise.resolve();
  run(1);
  expect(brushes.ticks(0, Kind.stone).map((tick) => tick.times)).toEqual([20]);
});
