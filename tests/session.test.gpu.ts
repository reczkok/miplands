import { expect, it } from 'vitest';
import type { Tick } from '../src/tools/brushes.ts';
import { Kind } from '../src/world/cells.ts';
import type { Aim, Command, Scene, Verb } from '../src/app/scene.ts';
import * as sessionOf from '../src/app/session.ts';
import { replay, storeHash } from './replay.ts';
import { landed } from './shoot.ts';

const STEP = 1 / 60;

/** A world the player stands still in, its blocks ready. */
async function world() {
  const shot = await landed(160, 90);
  shot.scene.player.update = () => {};
  return shot;
}

/** Runs frames until the edits are in, and a second more. */
async function settle(shot: Awaited<ReturnType<typeof world>>) {
  for (let n = 0; n < 900 && shot.scene.blocks.working; n++) await shot.run(1, STEP);
  await shot.run(60, STEP);
}

/** Aims at the top of a column, from above. */
function topOf(scene: Scene, x: number, z: number): Aim {
  let y = scene.blocks.ground(x, z) + 2;
  while (y > 0 && scene.blocks.get(x, y, z) === Kind.air) y--;
  return { found: true, x, y, z, nx: 0, ny: 1, nz: 0 };
}

/**
 * The page's commands, given in one world and recorded: a dig, a place, five Level pads,
 * the last undone, and a charge set down to burst. Each replay applies the records as they were
 * resolved, and lands on the bricks the recording left, twice over.
 */
it('replays the commands a session accepted to the bricks they left, twice', async () => {
  const shot = await world();
  const { scene } = shot;
  const recorder = sessionOf.create(scene, { width: () => 160, height: () => 90, upscale: () => 1 });
  let clock = 0;
  const frames = async (count: number) => {
    for (let n = 0; n < count; n++) {
      recorder.now = clock;
      await shot.run(1, STEP);
      clock += STEP;
    }
  };
  const [px, pz] = [Math.floor(scene.player.position[0]!), Math.floor(scene.player.position[2]!)];
  scene.select(Kind.stone);
  const give = async (command: Command | undefined) => {
    expect(command).toBeDefined();
    recorder.now = clock;
    if (scene.apply(command!)) recorder.command(command!);
    await frames(2);
  };
  const at = (verb: Verb, dx: number, dz: number) => scene.command(verb, topOf(scene, px + dx, pz + dz));
  const tick = (dx: number, dz: number): Tick => {
    const { x, y, z } = topOf(scene, px + dx, pz + dz);
    return {
      brush: 'level',
      target: { x, y, z, nx: 0, ny: 1, nz: 0 },
      radius: 3,
      strength: 1,
      inverse: false,
      kind: Kind.stone,
      level: y + 3,
    };
  };
  await give(at('dig', 6, 0));
  await give(at('place', 8, 0));
  for (const dx of [16, 17, 18]) await give({ command: 'tick', tick: tick(dx, -6) });
  await give({ command: 'lift' });
  for (const dx of [20, 21]) await give({ command: 'tick', tick: tick(dx, 8) });
  await give({ command: 'lift' });
  await give({ command: 'undo' });
  await give(at('set', -10, 6));
  const commands = recorder.acts.map((done) => ('command' in done ? done.command : done.act));
  expect(commands).toEqual(['dig', 'place', 'tick', 'tick', 'tick', 'lift', 'tick', 'tick', 'lift', 'undo', 'set']);
  // The charge bursts in the seconds after
  const end = clock + 6;
  await frames(Math.round((end - clock) / STEP));
  await settle(shot);
  const session: sessionOf.Session = {
    start: { time: end, state: { query: '', page: { width: 160, height: 90, devicePixelRatio: 1, upscale: 1 } } },
    fields: sessionOf.FIELDS,
    frames: 0,
    path: [],
    acts: JSON.parse(JSON.stringify(recorder.acts)),
  };
  const recorded = storeHash(scene.blocks.bricks);
  shot.destroy();

  const hashes: string[] = [];
  for (let n = 0; n < 2; n++) {
    const again = await world();
    await replay({ scene: again.scene, run: (dt) => again.run(1, dt) }, session);
    await settle(again);
    hashes.push(storeHash(again.scene.blocks.bricks));
    again.destroy();
  }
  expect(hashes).toEqual([recorded, recorded]);
}, 300_000);
