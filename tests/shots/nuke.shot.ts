import { it } from 'vitest';
import { facing } from '../../src/sim/player.ts';
import { SPAWN } from '../../src/app/scene.ts';
import { HOURS } from '../../src/render/sky.ts';
import { place, savePng, stage } from '../shoot.ts';

/**
 * A big charge's mushroom at 1600×900, into shots/generated/nuke/`<run>`/: set off by spawn and
 * seen from the ground 1,500 cells off and from the air, at golden hour and noon, a frame at each
 * of `TIMES` seconds after the burst. `RUNS` picks some.
 */
const [, NOON, GOLDEN] = HOURS;
const [WIDTH, HEIGHT] = [1600, 900];
const TIMES = [0.5, 2, 5, 10, 20, 30];
/** How far off the eye stands, how high over the land, and how high over the burst it looks. */
const VIEWS = {
  ground: { away: 1500, lift: 3, looks: 450, held: false },
  air: { away: 1300, lift: 700, looks: 350, held: true },
};

async function film(name: string, view: (typeof VIEWS)[keyof typeof VIEWS], hour: number) {
  const shot = await stage(WIDTH, HEIGHT, { aim: false, clouds: true });
  try {
    const { scene } = shot;
    scene.freezeHour();
    const [bx, , bz] = SPAWN.position.map(Math.floor) as [number, number, number];
    const [fx, , fz] = facing(SPAWN.yaw, 0);
    const [ex, ez] = [bx - fx * view.away, bz - fz * view.away];
    await place(shot, { name, hour, at: [ex, ez], lift: view.lift, yaw: SPAWN.yaw, pitch: 0 });
    const { player, blocks } = scene;
    const eye = [...player.position];
    // From the air the volume is held round the burst, so its crater is cut; on the ground it stays
    // round the eye, whose land the near view needs, and the far land under the burst stands in
    if (view.held) {
      scene.holdAt([bx, 0, bz]);
      for (let n = 0; n < 400 && !(blocks.ready && blocks.holds(bx, bz) && blocks.ground(bx, bz) > 0); n++) await shot.run(1, 1 / 30);
    }
    const ground = view.held ? blocks.ground(bx, bz) : (scene.terrain.landAt(bx, bz) ?? 0);
    const pitch = Math.atan2(ground + view.looks - player.eye[1], view.away);
    const hold = () => {
      player.velocity.fill(0);
      player.position.splice(0, 3, ...eye);
      player.face(SPAWN.yaw, pitch);
    };
    hold();
    await shot.run(30, 1 / 30);
    scene.setOffBig([bx + 0.5, ground, bz + 0.5]);
    let t = 0;
    for (const time of TIMES) {
      while (t < time - 1e-6) {
        const dt = Math.min(time - t, t < 2 ? 1 / 30 : 1 / 15);
        hold();
        await shot.run(1, dt);
        t += dt;
      }
      savePng(`nuke/${name}/${String(time).padStart(4, '0')}s`, WIDTH, HEIGHT, await shot.pixels());
    }
  } finally {
    shot.destroy();
  }
}

it('films a big charge mushroom from afar', async () => {
  const only = process.env.RUNS?.split(',');
  const runs: [string, () => Promise<void>][] = [
    ['ground-golden', () => film('ground-golden', VIEWS.ground, GOLDEN)],
    ['air-golden', () => film('air-golden', VIEWS.air, GOLDEN)],
    ['ground-noon', () => film('ground-noon', VIEWS.ground, NOON)],
    ['air-noon', () => film('air-noon', VIEWS.air, NOON)],
  ];
  for (const [name, run] of runs) if (!only || only.includes(name)) await run();
}, 3_600_000);
