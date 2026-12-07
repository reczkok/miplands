import { writeFileSync } from 'node:fs';
import { it } from 'vitest';
import { Kind } from '../../src/world/cells.ts';
import { changeOf, landed } from '../shoot.ts';

/**
 * How a brush feels in time, on dawn.node: for each brush and radius, aimed at the ground about 60
 * cells off as the owner brushes from flight, the frames from a press to the first change the
 * picture shows near the crosshair (the ring and ghost hidden), how many cells a held second
 * changes and how far its aim moves meanwhile, and the main thread's time a frame while brushing
 * against standing still. Frames run 1/60 s apart, so a frame count reads as sixtieths of a second.
 */
it('times how brushes respond', async () => {
  const shot = await landed(640, 360);
  const { scene } = shot;
  const { player, brushes, blocks } = scene;
  if (!player.flying) player.toggleFlying();
  scene.freezeHour();
  const [sx, sz] = [Math.floor(player.position[0]), Math.floor(player.position[2])];
  const groundOf = (x: number, z: number) => (blocks.holds(x, z) ? blocks.ground(x, z) : (blocks.top(x, z) ?? 0));
  const rows: string[] = [];
  /** The share of the middle third of the picture that differs from `before`. */
  const middle = new Uint8Array(640 * 360);
  for (let y = 120; y < 240; y++) for (let x = 213; x < 427; x++) middle[y * 640 + x] = 1;
  const frame = async (held = true) => {
    if (held) for (const tick of brushes.ticks(1 / 60, Kind.stone)) brushes.apply(tick);
    await shot.run(1);
  };
  /** Stands the eye 40 over and 40 back from a column's ground, looking at it. */
  const aimAt = async (x: number, z: number) => {
    const ground = groundOf(x, z);
    player.position.splice(0, 3, x + 0.5, ground + 40, z + 40.5);
    await shot.run(1);
    const [dx, dy, dz] = [0, ground - 0.5 - player.eye[1]!, -40];
    player.face(Math.atan2(-dx, -dz), Math.atan2(dy, Math.hypot(dx, dz)));
  };
  /** Whether the aim at a column lands on it, dry. */
  const dry = async (x: number, z: number) => {
    await aimAt(x, z);
    if (!brushes.on) brushes.toggle();
    await shot.run(2);
    const [, ax, az] = /column\s+(-?\d+),\s+(-?\d+)/.exec(brushes.describe())?.map(Number) ?? [];
    const ok = !brushes.describe().includes('water') && Math.hypot(ax! - x, az! - z) < 3;
    brushes.toggle();
    return ok;
  };
  // Dry patches near the start, each with a dry one 35 cells east for the held second
  const patches: (readonly [number, number])[] = [];
  for (let n = 0; n < 60 && patches.length < 9; n++) {
    const [x, z] = [sx + ((n % 6) - 2) * 45, sz + (Math.floor(n / 6) - 4) * 45];
    if ((await dry(x, z)) && (await dry(x + 35, z))) patches.push([x, z]);
  }
  writeFileSync(new URL('../../../sessions/brushes-feel/feel.txt', import.meta.url), `${patches.length} dry patches\n`, { flag: 'a' });
  const solidIn = (min: readonly number[], size: number) => {
    let count = 0;
    for (let y = min[1]!; y < min[1]! + size; y++)
      for (let z = min[2]!; z < min[2]! + size; z++)
        for (let x = min[0]!; x < min[0]! + size; x++)
          if (blocks.holds(x, z) ? blocks.solid(x, y, z) : y < (blocks.top(x, z) ?? -Infinity)) count++;
    return count;
  };
  const cases: [brush: string, inverse: boolean, radius: number][] = [
    ['sphere', true, 5],
    ['sphere', true, 14],
    ['sphere', false, 5],
    ['raise', false, 5],
    ['raise', false, 16],
    ['raise', true, 16],
    ['smooth', false, 16],
    ['water', false, 5],
    ['water', false, 26],
  ];
  // CASES=0,3 runs some of them, by their places in the list
  const picked = process.env.CASES?.split(',').map(Number);
  let column = 0;
  for (const [brush, inverse, radius] of cases.filter((_, n) => !picked || picked.includes(n))) {
    // A fresh dry patch for each
    const [x, z] = patches[column++ % patches.length]!;
    if (brushes.on) brushes.toggle();
    await aimAt(x, z);
    brushes.choose(brush);
    brushes.setRadius(radius);
    // Settled, the picture without the ring is the one a press should change
    await shot.run(40);
    const before = await shot.pixels();
    await shot.run(1);
    const noise = changeOf(before, await shot.pixels(), undefined, middle).share;
    // A land brush's tap: one frame with brushes on finds the aim and takes the press's first tick,
    // then the ring goes and the tick's change is waited for; water is held, its ring in both pictures
    const pouring = brush === 'water';
    brushes.toggle();
    await shot.run(1);
    const target = brushes.describe();
    const pressed = pouring ? await shot.pixels() : before;
    brushes.press(inverse);
    await frame();
    if (!pouring) brushes.toggle();
    let seen = -1;
    for (let n = 1; n <= 60 && seen < 0; n++) {
      await frame(pouring);
      if (changeOf(pressed, await shot.pixels(), undefined, middle).share > Math.max(0.01, noise * 4)) seen = n + 1;
    }
    if (pouring) brushes.toggle();
    // A held second at the same aim, from a fresh patch beside it
    const [hx, hz] = [x + 35, z];
    await aimAt(hx, hz);
    brushes.toggle();
    await shot.run(30);
    const ground = blocks.ground(hx, hz);
    const box = [hx - 40, ground - 60, hz - 40];
    const solidBefore = solidIn(box, 80);
    const aims: number[] = [];
    const record: number[] = [];
    const still: number[] = [];
    const gpu: number[] = [];
    const stillGpu: number[] = [];
    for (let n = 0; n < 10; n++) {
      const [cpu, done] = await shot.timed();
      still.push(cpu);
      stillGpu.push(done);
    }
    brushes.press(inverse);
    for (let n = 0; n < 60; n++) {
      for (const tick of brushes.ticks(1 / 60, Kind.stone)) brushes.apply(tick);
      const [cpu, done] = await shot.timed();
      record.push(cpu);
      gpu.push(done);
      // How far the aim lies from the eye, from the column and ground the readout names
      const [, ax, az, ay] = /column\s+(-?\d+),\s+(-?\d+): ground\s+(\d+)/.exec(brushes.describe())?.map(Number) ?? [];
      aims.push(Math.hypot(ax! + 0.5 - player.eye[0]!, ay! - player.eye[1]!, az! + 0.5 - player.eye[2]!));
    }
    brushes.lift();
    // What is still waiting goes in before counting
    for (let n = 0; n < 120 && blocks.working; n++) await shot.run(1);
    const changed = Math.abs(solidIn(box, 80) - solidBefore);
    brushes.toggle();
    const median = (values: number[]) => [...values].sort((a, b) => a - b)[Math.floor(values.length / 2)]!;
    const p95 = (values: number[]) => [...values].sort((a, b) => a - b)[Math.floor(values.length * 0.95)]!;
    rows.push(
      `${brush}${inverse ? '-' : '+'} r${radius}: first change seen after ${seen < 0 ? '>60' : seen} frames; held 1 s changes ${changed.toLocaleString('en')} solid cells; ` +
        `aim ${aims[0]!.toFixed(0)} → ${aims.at(-1)!.toFixed(0)} cells off; main thread a frame ${median(record).toFixed(1)} ms median, ${p95(record).toFixed(1)} p95 (still ${median(still).toFixed(1)}); GPU wait ${median(gpu).toFixed(1)} ms (still ${median(stillGpu).toFixed(1)}); noise ${(noise * 100).toFixed(2)}% · ${target}`,
    );
  }
  writeFileSync(new URL('../../../sessions/brushes-feel/feel.txt', import.meta.url), `${rows.join('\n')}\n`, { flag: 'a' });
  shot.destroy();
}, 900_000);
