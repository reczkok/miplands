import { writeFileSync } from 'node:fs';
import { it } from 'vitest';
import { Kind } from '../../src/world/cells.ts';
import { QUALITY } from '../../src/app/scene.ts';
import { landed } from '../shoot.ts';

/**
 * Input to what shows, for the sphere brush on dawn.node at 2560×1440 on Max, from 40 over and 40
 * back: a size step, each way and at the large sizes, until the ghost is back and how long it went
 * blank; an aim moved a little; a tap's first change; and a held sweep's ticks against the wall
 * clock. `LOAD` sets the load: `idle`; `slow`, every frame padded to `PAD` milliseconds, as a
 * GPU shared with other work leaves them; `busy`, a big charge going off 90 cells aside, blasts 30
 * to 50 cells off and a flood welling beside the aim. Appended to `LOAD_OUT` under `LABEL`.
 */
const LOAD = process.env.LOAD ?? 'idle';
const PAD = Number(process.env.PAD ?? 60);

it('times brush feedback under load', async () => {
  const shot = await landed(2560, 1440, { ...QUALITY.max });
  const { scene } = shot;
  const { player, brushes, blocks } = scene;
  if (!player.flying) player.toggleFlying();
  scene.freezeHour();
  const [x, z] = [Math.floor(player.position[0]!), Math.floor(player.position[2]!)];
  const ground = blocks.holds(x, z) ? blocks.ground(x, z) : (blocks.top(x, z) ?? 0);
  const eye = [x + 0.5, ground + 40, z + 40.5];
  const place = () => {
    player.velocity.fill(0);
    player.position.splice(0, 3, ...eye);
  };
  place();
  await shot.run(1);
  const pitch = Math.atan2(ground - 0.5 - player.eye[1]!, 40);
  let yaw = 0;
  player.face(yaw, pitch);
  await shot.run(30);

  // A brush stroke's stamps, told apart from the blasts' by the call they come from
  let brushing = false;
  let stamps = 0;
  const stamped: number[] = [];
  const stamp = blocks.stamp;
  blocks.stamp = (shaping, then, asked) => {
    const ours = brushing;
    stamp(
      shaping,
      (shapes) => {
        if (ours) stamped.push(performance.now());
        then?.(shapes);
      },
      asked,
    );
  };
  const apply = (dt: number) => {
    let times = 0;
    for (const tick of brushes.ticks(dt, Kind.stone)) {
      brushing = true;
      brushes.apply(tick);
      brushing = false;
      stamps++;
      times += tick.times ?? 1;
    }
    return times;
  };

  let frames = 0;
  let previous = performance.now();
  let blasts = 0;
  const durations: number[] = [];
  const load = () => {
    if (LOAD !== 'busy') return;
    if (frames % 900 === 0) scene.setOffBig([x + 90.5, ground, z + 0.5]);
    if (frames % 600 === 0)
      for (const [dx, dz] of [
        [-6, -10],
        [6, -10],
        [0, -16],
      ])
        scene.fluid.pour(x + dx, z + dz, { water: 6, reach: 3, seconds: 20 });
    if (frames % 40 === 20) {
      const turn = ++blasts * 2.4;
      const [bx, bz] = [x + Math.round(Math.cos(turn) * 40), z + Math.round(Math.sin(turn) * 40)];
      scene.blast([bx + 0.5, blocks.holds(bx, bz) ? blocks.ground(bx, bz) : ground, bz + 0.5], 4);
    }
  };
  /** One frame as the game runs it, `each` given the seconds since the last; padded under `slow`. */
  const frame = async (each?: (dt: number) => void) => {
    const began = performance.now();
    const dt = Math.min(0.1, Math.max(1 / 240, (began - previous) / 1000));
    previous = began;
    load();
    place();
    each?.(dt);
    await shot.run(1, dt);
    if (LOAD === 'slow') {
      const left = PAD - (performance.now() - began);
      if (left > 0) await new Promise((done) => setTimeout(done, left));
    }
    frames++;
    durations.push(performance.now() - began);
  };
  /** Frames until `done`, and the milliseconds they took and the ghost showed nothing. */
  const until = async (done: () => boolean, cap = 900) => {
    const began = performance.now();
    let [count, blank] = [0, 0];
    // The change shows from the next frame on, so one runs before `done` is asked
    do {
      const at = performance.now();
      await frame();
      count++;
      if (brushes.ghostFaces === 0) blank += performance.now() - at;
    } while (!done() && count < cap);
    return { frames: count, ms: performance.now() - began, blank };
  };
  const ghosted = () => !brushes.laying && brushes.ghostFaces > 0;
  const rows: string[] = [];
  const row = (name: string, { frames: count, ms, blank }: Awaited<ReturnType<typeof until>>) =>
    rows.push(
      `${name.padEnd(26)} ghost back ${ms.toFixed(0).padStart(5)} ms in ${String(count).padStart(3)} frames · blank ${blank.toFixed(0).padStart(5)} ms`,
    );

  // The load warms up before anything is timed
  for (let n = 0; n < 120; n++) await frame();
  brushes.toggle();
  brushes.choose('sphere');
  brushes.setRadius(16);
  await until(ghosted);

  for (const [name, change] of [
    ['size 16 → 24', () => brushes.turn(1, 'radius')],
    ['size 24 → 16', () => brushes.turn(-1, 'radius')],
    ['size 16 → 12', () => brushes.turn(-1, 'radius')],
    ['size 12 → 16', () => brushes.turn(1, 'radius')],
    ['strength 100 → 75%', () => brushes.turn(-1, 'strength', true)],
    ['strength 75 → 100%', () => brushes.turn(1, 'strength')],
  ] as const) {
    change();
    row(name, await until(ghosted));
  }
  brushes.setRadius(32);
  await until(ghosted);
  brushes.turn(1, 'radius');
  row('size 32 → 48', await until(ghosted));
  brushes.turn(-1, 'radius');
  row('size 48 → 32', await until(ghosted));
  brushes.setRadius(16);
  await until(ghosted);
  for (const turn of [0.06, -0.06]) {
    yaw += turn;
    player.face(yaw, pitch);
    row(`aim ${turn > 0 ? 'left' : 'right'} ≈2.5 cells`, await until(ghosted));
  }

  // A tap: pressed for three frames, then the stamp that lands its first change, which the next frame draws
  for (const tap of [1, 2]) {
    yaw += 0.3 * (tap === 1 ? 1 : -2);
    player.face(yaw, pitch);
    await until(ghosted);
    stamped.length = 0;
    const began = performance.now();
    brushes.press(true);
    let pressed = 0;
    while (stamped.length === 0 && pressed < 300) {
      await frame((dt) => apply(dt));
      if (++pressed === 3) brushes.lift();
    }
    if (pressed < 3) brushes.lift();
    const landed = stamped[0]! - began;
    await frame();
    rows.push(
      `tap ${tap}                      stamped ${landed.toFixed(0).padStart(5)} ms after the press, in frame ${pressed} · drawn ${(performance.now() - began).toFixed(0)} ms`,
    );
  }

  // A held sweep for two seconds by the wall clock: ticks due, asked for and stamped, and the
  // frames a stroke waited on the tick before
  yaw += 0.3;
  player.face(yaw, pitch);
  await until(ghosted);
  stamped.length = 0;
  stamps = 0;
  const began = performance.now();
  let [asked, waited, heldFrames] = [0, 0, 0];
  brushes.press(true);
  while (performance.now() - began < 2000) {
    const n = heldFrames++;
    await frame((dt) => {
      player.face(yaw + Math.sin(n / 20) * 0.2, pitch);
      const times = apply(dt);
      asked += times;
      if (times === 0) waited++;
    });
  }
  const held = performance.now() - began;
  brushes.lift();
  const atLift = stamped.length;
  const drained = await until(() => stamped.length >= stamps);
  const gaps = stamped.map((at, n) => at - (stamped[n - 1] ?? began));
  rows.push(
    `held ${(held / 1000).toFixed(1)} s sweep             ${Math.round((held / 1000) * 20)} ticks due · ${asked} asked in ${stamps} stamps · ${atLift} stamped by the lift · ` +
      `${waited} of ${heldFrames} frames asked none · worst gap ${Math.max(...gaps).toFixed(0)} ms · last stamp ${drained.ms.toFixed(0)} ms after the lift`,
  );
  const sorted = [...durations].sort((a, b) => a - b);
  rows.unshift(
    `${process.env.LABEL ?? ''} · load ${LOAD}${LOAD === 'slow' ? ` ${PAD} ms` : ''} · frame median ${sorted[sorted.length >> 1]!.toFixed(1)} ms, p95 ${sorted[Math.floor(sorted.length * 0.95)]!.toFixed(1)} ms over ${frames}`,
  );
  writeFileSync(process.env.LOAD_OUT ?? 'brushload.txt', `${rows.join('\n')}\n\n`, { flag: 'a' });
  shot.destroy();
}, 900_000);
