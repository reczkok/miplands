import { appendFileSync } from 'node:fs';
import { instrument, type GpuCommand } from '@typegpu/kit/debug/recording';
import { it, onTestFinished } from 'vitest';
import { facing } from '../../src/sim/player.ts';
import { UPSCALE } from '../../src/app/scene.ts';
import { outputPath, place, savePng, stage } from '../shoot.ts';
import type { View } from '../../src/app/views.ts';

/**
 * The smear as the game shows it in daylight: the eye flies over forested hills and turns, TAA
 * on, the world drawn at the preset's `UPSCALE` and `WORLD` percent of that, and every `EVERY`th
 * frame saved whole, at 1:1, as `OUT/LABEL/<move>-<frame>.png`, for crops and diffs against a
 * reference run. `REF=1` draws the reference: full size, no upscale. `NOTAA=1` turns TAA off.
 * `SWING=ms`, with `BUDGET` set so the GPU times frames, swings a frame budget between that and
 * none every `SWING_FRAMES` frames, so dynamic resolution steps the world's size, and logs the
 * widths it took. `MOVES=fly,turn` picks moves.
 * `COST=1` saves nothing and instead times the TAA resolve on the GPU, the median over the move's
 * frames after the first 30, into `OUT/cost.txt`.
 */
const [WIDTH, HEIGHT] = [Number(process.env.WIDTH ?? 1280), Number(process.env.HEIGHT ?? 720)];
const FRAMES = Number(process.env.FRAMES ?? 90);
const EVERY = Number(process.env.EVERY ?? 15);
const OUT = process.env.OUT ?? 'smear';
const LABEL = process.env.LABEL ?? 'base';
const SWING = process.env.SWING ? Number(process.env.SWING) : undefined;
const SWING_FRAMES = Number(process.env.SWING_FRAMES ?? 20);

/** Over the wooded hills by the recipe bench, at noon, looking down across the crowns. */
const HILLS: View = { name: 'hills', hour: 13, at: [3670, -2894], height: 74, yaw: 0.85, pitch: -0.3 };

/** The least height over the ground ahead, in cells. */
const LIFT = 30;

/** Cells a second ahead and radians a second of yaw. */
const MOVES = {
  fly: [45, 0],
  turn: [0, 0.6],
  flyturn: [45, 0.4],
  fast: [160, 0.25],
} as const;

/** The GPU time of the passes that ran the TAA pipeline, per frame, from the first frame on. */
function taaTimer() {
  let frames: number[][] = [[]];
  const all: GpuCommand[] = [];
  const instrumentation = instrument({ frames: 'animate' });
  instrumentation.start({
    capturing: () => false,
    splitComputePasses: () => false,
    deviceRequested() {},
    frameStarted() {},
    callbackTimed() {},
    submitted(commands) {
      all.push(...commands);
      frames.at(-1)!.push(...commands.map((_, k) => all.length - commands.length + k));
    },
    timed() {},
  });
  onTestFinished(() => instrumentation[Symbol.dispose]());
  return {
    next: () => frames.push([]),
    reset: () => (frames = [[]]),
    async medianMs(skip: number) {
      for (let n = 0; n < 200 && all.some((pass) => pass.timestamps === 'written' && pass.end === undefined); n++)
        await new Promise((done) => setTimeout(done, 10));
      const times = frames.slice(skip, -1).map((frame) =>
        frame
          .map((at) => all[at]!)
          .filter((pass) => pass.pipelines.includes('taa') && pass.start !== undefined && pass.end !== undefined)
          .reduce((sum, pass) => sum + Number(pass.end! - pass.start!) / 1e6, 0),
      );
      return times.sort((a, b) => a - b)[Math.floor(times.length / 2)]!;
    },
  };
}

it('shoots the smear in flight', async () => {
  const only = process.env.MOVES?.split(',');
  const timer = process.env.COST ? taaTimer() : undefined;
  const reference = Boolean(process.env.REF);
  const notes: string[] = [];
  for (const [move, [speed, turn]] of Object.entries(MOVES)) {
    if (only && !only.includes(move)) continue;
    // A stage of its own, so a move's frames are the same whichever others run
    const shot = await stage(WIDTH, HEIGHT, {
      smooth: !process.env.NOTAA,
      ...(reference ? { upscale: 1, world: 1 } : { upscale: UPSCALE }),
    });
    const { scene } = shot;
    await place(shot, HILLS);
    scene.freezeHour();
    const start = [...scene.player.position];
    const [yaw, pitch] = [scene.player.yaw, scene.player.pitch];
    const scales: string[] = [];
    timer?.reset();
    // Held at least `LIFT` over the ground a second ahead, eased so it never steps
    let height = start[1]!;
    for (let n = 0; n < FRAMES; n++) {
      const t = n / 60;
      const heading = yaw + turn * t;
      const [dx, , dz] = facing(yaw + (turn * t) / 2, 0);
      const [x, z] = [start[0]! + dx * speed * t, start[2]! + dz * speed * t];
      let ground = 0;
      for (let k = 0; k <= 4; k++)
        ground = Math.max(ground, scene.terrain.heightAt(x + (dx * speed * k) / 4, z + (dz * speed * k) / 4) ?? 0);
      height += (Math.max(start[1]!, ground + LIFT) - height) * 0.2;
      scene.player.position.splice(0, 3, x, height, z);
      scene.player.velocity.fill(0);
      scene.player.face(heading, pitch);
      if (SWING !== undefined && n % SWING_FRAMES === 0) scene.setBudget((n / SWING_FRAMES) % 2 === 0 ? SWING : undefined);
      await shot.run(1, 1 / 60);
      timer?.next();
      if (timer) continue;
      if (SWING !== undefined) scales.push(`${n}:${scene.screen.regions.hdr.width}`);
      if (n % EVERY === EVERY - 1) savePng(`${OUT}/${LABEL}/${move}-${n + 1}`, WIDTH, HEIGHT, await shot.pixels());
    }
    if (scales.length) notes.push(`${LABEL} ${move} widths ${scales.join(' ')}`);
    if (timer)
      appendFileSync(
        outputPath(`${OUT}/cost.txt`),
        `${LABEL} ${move} ${WIDTH}x${HEIGHT} world ${scene.screen.regions.hdr.width}: taa ${(await timer.medianMs(30)).toFixed(3)} ms\n`,
      );
    shot.destroy();
  }
  if (notes.length) appendFileSync(outputPath(`${OUT}/swing.txt`), `${notes.join('\n')}\n`);
}, 3_600_000);
