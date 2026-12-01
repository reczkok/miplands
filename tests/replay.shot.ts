import { readFileSync, writeFileSync } from 'node:fs';
import { it } from 'vitest';
import type { Session } from '../src/session.ts';
import { replay, storeHash } from './replay.ts';
import { outputPath, savePng, stage } from './shoot.ts';

// Replays a session file on dawn.node: `SESSION=<file>`, with `AT=12,20` seconds into the
// recording to save frames as shots/generated/<TAG>-<seconds>s.png. `SCALE` shrinks the page's size.
// Its notes go to shots/generated/<TAG>.txt, ending with a hash of the brick store, which
// replaying the same file again gives again.

it.skipIf(!process.env.SESSION)('replays a recorded session', async () => {
  const session = JSON.parse(readFileSync(process.env.SESSION!, 'utf8')) as Session;
  const { width, height, devicePixelRatio, upscale } = session.start.state.page;
  const scale = Number(process.env.SCALE ?? 1);
  const [w, h] = [Math.round(width * devicePixelRatio * scale), Math.round(height * devicePixelRatio * scale)];
  const tag = process.env.TAG ?? 'replay';
  const at = (process.env.AT ?? '').split(',').filter(Boolean).map(Number);
  const shot = await stage(w, h, { upscale });
  for (let n = 0; n < 300 && !shot.loam.blocks.ready; n++) await shot.run(1);
  const driver = { loam: shot.loam, run: (dt: number) => shot.run(1, dt) };
  const notes = await replay(driver, session, async (_, seconds) => {
    const due = at.findIndex((t) => seconds >= t - 1e-4);
    if (due < 0) return;
    savePng(`${tag}-${at[due]}s`, w, h, await shot.pixels());
    at.splice(due, 1);
  });
  for (let n = 0; n < 900 && shot.loam.blocks.working; n++) await shot.run(1);
  notes.push(`bricks ${storeHash(shot.loam.blocks.bricks)} at revision ${shot.loam.blocks.bricks.revision}`);
  writeFileSync(outputPath(`${tag}.txt`), notes.join('\n'));
  shot.destroy();
}, 3_600_000);
