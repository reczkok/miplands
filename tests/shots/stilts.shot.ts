import { writeFileSync } from 'node:fs';
import { it } from 'vitest';
import { landed, outputPath, savePng } from '../shoot.ts';

const [W, H] = [1280, 720];
const CROP = 320;
/** What each part films: how far the eye stands from the stilt, how long it runs first, and the hour. */
const PARTS = [
  { name: 'wade', far: 22, before: 10, hour: 10 },
  { name: 'fold', far: 16, before: 1, hour: 22 },
  { name: 'flee', far: 9, before: 5, hour: 10 },
] as const;
const FRAMES = 48;

// Films one stilt in the shallows by the start at full size, the eye following it smoothly:
// `TAG` names the output, shots/generated/stilts-<TAG>-<part>-*.png, and the state of each frame
it('films a stilt wading, folding and fleeing', async () => {
  const tag = process.env.TAG ?? 'now';
  const shot = await landed(W, H, { seeded: true });
  const { scene } = shot;
  const { player, stilts } = scene;
  if (!player.flying) player.toggleFlying();
  for (let n = 0; n < 600 && stilts.homes().length === 0; n++) await shot.run(1);
  await shot.run(120);
  const [sx, , sz] = player.position;
  const i = stilts.stilts
    .map((s, n) => [n, stilts.shown(n) ? Math.hypot(s.x - sx!, s.z - sz!) : Infinity] as const)
    .sort((a, b) => a[1] - b[1])[0]![0];
  const stilt = stilts.stilts[i]!;
  const notes: string[] = [];
  const aim = [stilt.x, stilt.bed + 3, stilt.z];
  let from = Math.atan2(sz! - stilt.z, sx! - stilt.x);
  for (const part of PARTS) {
    scene.day.hour = part.hour;
    const frames: Uint8Array[] = [];
    const total = Math.round(part.before * 60) + FRAMES;
    for (let f = 0; f < total; f++) {
      scene.day.hour = part.hour;
      // The eye eases after the stilt, standing `far` away on the side it came from
      aim[0] += (stilt.x - aim[0]!) * 0.05;
      aim[1] += (stilt.bed + 3 - aim[1]!) * 0.05;
      aim[2] += (stilt.z - aim[2]!) * 0.05;
      const eye = [aim[0]! + Math.cos(from) * part.far, stilt.water + 3.5, aim[2]! + Math.sin(from) * part.far];
      player.velocity.fill(0);
      player.position.splice(0, 3, eye[0]!, eye[1]! - (player.eye[1] - player.position[1]!), eye[2]!);
      const [dx, dy, dz] = [aim[0]! - eye[0]!, aim[1]! - eye[1]!, aim[2]! - eye[2]!];
      player.face(Math.atan2(-dx, -dz), Math.atan2(dy, Math.hypot(dx, dz)));
      await shot.run(1, 1 / 60);
      if (f < total - FRAMES) continue;
      const pixels = await shot.pixels();
      const crop = new Uint8Array(CROP * CROP * 4);
      for (let y = 0; y < CROP; y++) {
        const at = ((H - CROP) / 2 + y) * W + (W - CROP) / 2;
        crop.set(pixels.subarray(at * 4, (at + CROP) * 4), y * CROP * 4);
      }
      frames.push(crop);
      const feet = stilt.feet.map((foot) => `${(foot.y - stilt.bed).toFixed(2)}${foot.t < 1 ? '^' : ''}`).join(' ');
      notes.push(
        `${part.name} ${f - (total - FRAMES)} state ${stilts.runner.state(i)} ${stilt.pace} x ${stilt.x.toFixed(3)} z ${stilt.z.toFixed(3)} heading ${stilt.heading.toFixed(3)} bed ${stilt.bed.toFixed(3)} water ${stilt.water.toFixed(3)} fold ${stilt.fold.toFixed(2)} feet ${feet}`,
      );
    }
    // Eight frames in a row, and every fourth frame of the whole
    const sheet = (picked: Uint8Array[], columns: number) => {
      const rows = Math.ceil(picked.length / columns);
      const out = new Uint8Array(columns * CROP * rows * CROP * 4);
      picked.forEach((crop, n) => {
        const [cx, cy] = [n % columns, Math.floor(n / columns)];
        for (let y = 0; y < CROP; y++)
          out.set(crop.subarray(y * CROP * 4, (y + 1) * CROP * 4), ((cy * CROP + y) * columns * CROP + cx * CROP) * 4);
      });
      return [columns * CROP, rows * CROP, out] as const;
    };
    savePng(`stilts-${tag}-${part.name}-run`, ...sheet(frames.slice(0, 8), 8));
    savePng(
      `stilts-${tag}-${part.name}-sheet`,
      ...sheet(
        frames.filter((_, n) => n % 4 === 0),
        6,
      ),
    );
    from = Math.atan2(player.position[2]! - stilt.z, player.position[0]! - stilt.x);
  }
  writeFileSync(outputPath(`stilts-${tag}.txt`), `${notes.join('\n')}\n`);
  shot.destroy();
}, 600_000);
