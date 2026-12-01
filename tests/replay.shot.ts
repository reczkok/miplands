import { appendFileSync, readFileSync, writeFileSync } from 'node:fs';
import { placeOf } from '../src/bricks.ts';
import { it } from 'vitest';
import { QUALITY } from '../src/scene.ts';
import { SPAN, WATERS } from '../src/terrain.ts';
import type { Session } from '../src/session.ts';
import { replay, storeHash } from './replay.ts';
import { outputPath, savePng, stage } from './shoot.ts';

// Replays a session file on dawn.node, up to `UNTIL` seconds if given: `SESSION=<file>`, with `AT=12,20` seconds into the
// recording to save frames as shots/generated/<TAG>-<seconds>s.png. `SCALE` shrinks the page's size,
// `QUALITY` names its preset, high unless given. The water steps come from the recorded address.
// Its notes go to shots/generated/<TAG>.txt, ending with a hash of the brick store, which
// replaying the same file again gives again.

it.skipIf(!process.env.SESSION)('replays a recorded session', async () => {
  const session = JSON.parse(readFileSync(process.env.SESSION!, 'utf8')) as Session;
  const { width, height, devicePixelRatio, upscale } = session.start.state.page;
  const scale = Number(process.env.SCALE ?? 1);
  const [w, h] = [Math.round(width * devicePixelRatio * scale), Math.round(height * devicePixelRatio * scale)];
  const tag = process.env.TAG ?? 'replay';
  const at = (process.env.AT ?? '').split(',').filter(Boolean).map(Number);
  const quality = (process.env.QUALITY ?? 'high') as keyof typeof QUALITY;
  const shot = await stage(w, h, { ...QUALITY[quality], upscale });
  const water = Number(new URLSearchParams(session.start.state.query).get('water'));
  if (water > 0) shot.loam.fluid.steps = water;
  for (let n = 0; n < 300 && !shot.loam.blocks.ready; n++) await shot.run(1);
  // NOLAKES=1 finds no lakes, where the build finds them
  if (process.env.NOLAKES === '1') (shot.loam.fluid as { findsLakes?: boolean }).findsLakes = false;
  const driver = { loam: shot.loam, run: (dt: number) => shot.run(1, dt) };
  // NOTES names a file that takes the lake's state every second, where the build finds lakes
  const lakeNotes = process.env.NOTES;
  let noted = -1;
  const frameAt = async (seconds: number) => {
    const due = at.findIndex((t) => seconds >= t - 1e-4);
    if (due < 0) return;
    savePng(`${tag}-${at[due]}s`, w, h, await shot.pixels());
    at.splice(due, 1);
  };
  const notes = await replay(driver, session, async (_, seconds) => {
    if (lakeNotes && Math.floor(seconds) > noted) {
      noted = Math.floor(seconds);
      const lake = (shot.loam.fluid as { lake?: { members: Map<number, unknown>; owned: Set<number>; head: number; drawn: number; levelAt?(key: number): number } }).lake;
      // Every fourth second, each member tile's place and the level it's drawn at, where the build draws levels a tile
      if (lake?.levelAt && noted % 4 === 0) writeFileSync(`${lakeNotes}.levels-${noted}.json`, JSON.stringify([...lake.members.keys()].map((key) => [...placeOf(key), lake.owned.has(key) ? lake.levelAt!(key) : null])));
      appendFileSync(lakeNotes, `${seconds.toFixed(2)} s: ${lake ? `lake ${lake.members.size} tiles, ${lake.owned.size} owned, head ${lake.head.toFixed(3)}, drawn ${lake.drawn.toFixed(3)}` : 'no lake'}, awake ${shot.loam.fluid.pooled.awake}\n`);
    }
    await frameAt(seconds);
  }, frameAt, Number(process.env.UNTIL ?? Infinity));
  // VIEWS, `;`-separated `x,y,z,yaw,pitch`, are views the replay goes on to, each held VIEW_HOLD seconds, two unless given, and
  // saved as <TAG>-view<n>.png at the end, and as <TAG>-view<n>-<s>s.png every VIEW_EVERY seconds of it if given, at HOUR if given
  const hour = process.env.HOUR ? Number(process.env.HOUR) : undefined;
  const held = Math.round(Number(process.env.VIEW_HOLD ?? 2) * 60);
  const each = Math.round(Number(process.env.VIEW_EVERY ?? 0) * 60);
  const views = (process.env.VIEWS ?? '').split(';').filter(Boolean).map((view) => view.split(',').map(Number));
  for (const [n, [x, y, z, yaw, pitch]] of views.entries()) {
    if (!shot.loam.player.flying) shot.loam.player.toggleFlying();
    for (let frame = 0; frame < held; frame++) {
      shot.loam.player.position.splice(0, 3, x!, y!, z!);
      shot.loam.player.face(yaw!, pitch!);
      if (hour !== undefined) shot.loam.day.hour = hour;
      await shot.run(1, 1 / 60);
      if (each > 0 && (frame + 1) % each === 0) savePng(`${tag}-view${n}-${(frame + 1) / 60}s`, w, h, await shot.pixels());
    }
    savePng(`${tag}-view${n}`, w, h, await shot.pixels());
    // MAPS names files that take level 0's heights and water words after each view, with the lake's tiles beside them
    if (process.env.MAPS) {
      const maps = await shot.loam.terrain.maps.read();
      const origin = shot.loam.terrain.origins[0]!;
      writeFileSync(`${process.env.MAPS}-${n}.bin`, new Uint32Array([...maps.slice(0, SPAN * SPAN), ...maps.slice(WATERS, WATERS + SPAN * SPAN)]));
      const lake = (shot.loam.fluid as { lake?: { members: Map<number, unknown>; owned: Set<number>; head: number; levelAt(key: number): number } }).lake;
      writeFileSync(`${process.env.MAPS}-${n}.json`, JSON.stringify({ origin: [origin.x, origin.y], span: SPAN, eye: [x, y, z], head: lake?.head, tiles: lake ? [...lake.members.keys()].map((key) => [...placeOf(key), lake.owned.has(key) ? lake.levelAt(key) : null, shot.loam.terrain.claimedOf(...placeOf(key))]) : [] }));
    }
  }
  for (let n = 0; n < 900 && shot.loam.blocks.working; n++) await shot.run(1);
  notes.push(`bricks ${storeHash(shot.loam.blocks.bricks)} at revision ${shot.loam.blocks.bricks.revision}`);
  writeFileSync(outputPath(`${tag}.txt`), notes.join('\n'));
  if (lakeNotes) appendFileSync(lakeNotes, notes.join('\n') + '\n');
  shot.destroy();
}, 3_600_000);
