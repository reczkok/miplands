import { appendFileSync } from 'node:fs';
import { it } from 'vitest';
import { LEVEL, SEA } from '../../src/world/cells.ts';
import { SPAWN } from '../../src/app/scene.ts';
import { landed, outputPath } from '../shoot.ts';

/**
 * The look under the water on dawn.node: stills from five eyes into shots/generated/under/,
 * `<view>-<TAG>.png`: shallow by a sunny shore, deep, the shallows at night, looking up at the
 * surface, and an eye straddling it. With `TIME=1` instead the median frame at 2560×1440 from
 * three of them, appended to shots/generated/under/timing.txt. `VIEWS=` picks some; `SHAFTS=0`
 * leaves the shafts out.
 */
const TIME = process.env.TIME === '1';
const [WIDTH, HEIGHT] = TIME ? [2560, 1440] : [1600, 900];
const TAG = process.env.TAG ?? 'base';
const PICKED = process.env.VIEWS?.split(',');
const SAMPLES = 240;

it('shows the looks under the water', { timeout: 900_000 }, async () => {
  const shot = await landed(WIDTH, HEIGHT, { shafts: process.env.SHAFTS !== '0' });
  const { scene } = shot;
  const { player, blocks, terrain, day } = scene;
  if (!scene.frozen.hour) scene.freezeHour();
  const land = (x: number, z: number) => terrain.landAt(x, z) ?? SEA;
  const [sx, , sz] = SPAWN.position;
  const ring = function* () {
    for (let r = 0; r <= 600; r += 3) {
      for (let a = 0; a < 96; a++)
        yield [Math.round(sx + Math.cos((a / 96) * Math.PI * 2) * r), Math.round(sz + Math.sin((a / 96) * Math.PI * 2) * r)] as const;
    }
  };
  /** Shallows 2 to 5 deep with a shore rising out of the sea 8 to 16 cells one way, and the way to it. */
  let shallow: { at: readonly [number, number]; way: readonly [number, number] } | undefined;
  /** The deepest water with water 8 deep all round it 8 cells out. */
  let deep: readonly [number, number] | undefined;
  for (const [x, z] of ring()) {
    if (!shallow && land(x, z) <= SEA - 2 && land(x, z) >= SEA - 5) {
      for (const way of [
        [1, 0],
        [0, 1],
        [-1, 0],
        [0, -1],
      ] as const) {
        if ([8, 12, 16].some((d) => land(x + way[0] * d, z + way[1] * d) >= SEA + 1) && land(x - way[0] * 6, z - way[1] * 6) <= SEA - 2)
          shallow = { at: [x, z], way };
      }
    }
    if (
      (!deep || land(x, z) < land(...deep)) &&
      land(x, z) <= SEA - 10 &&
      [
        [8, 0],
        [-8, 0],
        [0, 8],
        [0, -8],
      ].every(([dx, dz]) => land(x + dx!, z + dz!) <= SEA - 8)
    )
      deep = [x, z];
  }
  if (!shallow || !deep) throw new Error(`Found shallows ${shallow !== undefined}, deeps ${deep !== undefined}`);
  appendFileSync(
    outputPath('under/places.txt'),
    `shallow ${shallow.at} bed ${land(...shallow.at)} way ${shallow.way}; deep ${deep} bed ${land(...deep)}\n`,
  );
  const towardShore = Math.atan2(-shallow.way[0], -shallow.way[1]);
  const shallowEye = [shallow.at[0] + 0.5, land(...shallow.at) + 1.6, shallow.at[1] + 0.5];
  const views = [
    { name: 'shallow', hour: 12, eye: shallowEye, yaw: towardShore, pitch: -0.12 },
    { name: 'deep', hour: 14, eye: [deep[0] + 0.5, Math.max(land(...deep) + 2.5, SEA - 12), deep[1] + 0.5], yaw: 0.6, pitch: -0.3 },
    { name: 'night', hour: 23, eye: shallowEye, yaw: towardShore, pitch: -0.12 },
    { name: 'up', hour: 12, eye: [deep[0] + 0.5, SEA - 4, deep[1] + 0.5], yaw: 0.6, pitch: 0.75 },
    { name: 'straddle', hour: 12, eye: [shallowEye[0]!, LEVEL - 0.03, shallowEye[2]!], yaw: towardShore, pitch: 0 },
  ].filter(({ name }) => (PICKED ? PICKED.includes(name) : !TIME || ['shallow', 'deep', 'up'].includes(name)));

  player.toggleFlying();
  const pin = (eye: readonly number[]) => player.position.splice(0, 3, eye[0]!, eye[1]! - player.eyeHeight, eye[2]!);
  const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)]!;
  const timing = outputPath('under/timing.txt');
  if (TIME) appendFileSync(timing, `\n${new Date().toISOString()} ${WIDTH}x${HEIGHT}, ${SAMPLES} frames after 120\n`);
  for (const view of views) {
    day.hour = view.hour;
    pin(view.eye);
    player.face(view.yaw, view.pitch);
    for (let n = 0; n < 400 && !(blocks.ready && blocks.holds(Math.floor(view.eye[0]!), Math.floor(view.eye[2]!))); n++)
      await shot.run(1, 1 / 30);
    for (let n = 0; n < 60; n++) {
      pin(view.eye);
      await shot.run(1, 1 / 30);
    }
    if (TIME) {
      await shot.run(120);
      const gpu: number[] = [];
      for (let n = 0; n < SAMPLES; n++) gpu.push((await shot.timed())[1]);
      appendFileSync(timing, `${TAG} ${view.name}: gpu ${median(gpu).toFixed(2)} ms\n`);
    } else {
      await shot.shoot(`under/${view.name}-${TAG}`);
    }
  }
  shot.destroy();
});
