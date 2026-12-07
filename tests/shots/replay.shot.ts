import { createHash } from 'node:crypto';
import { appendFileSync, readFileSync, writeFileSync } from 'node:fs';
import { basename } from 'node:path';
import { placeOf } from '../../src/world/bricks.ts';
import { it, vi } from 'vitest';
import * as falls from '../../src/water/falls.ts';
import { VOLUME } from '../../src/world/cells.ts';
import { QUALITY } from '../../src/app/scene.ts';
import { SPAN, WATERS } from '../../src/terrain/terrain.ts';
import type { Session } from '../../src/app/session.ts';
import { census, generatedIn, type Box } from '../census.ts';
import { replay, storeHash } from '../replay.ts';
import { outputPath, savePng, stage } from '../shoot.ts';

// Replays a session file on dawn.node, up to `UNTIL` seconds if given: `SESSION=<file>`, with `AT=12,20` seconds into the
// recording to save frames as shots/generated/<TAG>-<seconds>s.png. `SCALE` shrinks the page's size,
// `QUALITY` names its preset, high unless given. The water steps come from the recorded address.
// Its notes go to shots/generated/<TAG>.txt, ending with a hash of the brick store, which
// replaying the same file again gives again. `NOFALLS=1` lists no falls, for the frame without them.

it.skipIf(!process.env.SESSION)(
  'replays a recorded session',
  async () => {
    const session = JSON.parse(readFileSync(process.env.SESSION!, 'utf8')) as Session;
    const { width, height, devicePixelRatio, upscale } = session.start.state.page;
    const scale = Number(process.env.SCALE ?? 1);
    const [w, h] = [Math.round(width * devicePixelRatio * scale), Math.round(height * devicePixelRatio * scale)];
    const tag = process.env.TAG ?? 'replay';
    const at = (process.env.AT ?? '').split(',').filter(Boolean).map(Number);
    const quality = (process.env.QUALITY ?? 'high') as keyof typeof QUALITY;
    if (process.env.NOFALLS === '1') {
      const create = falls.create;
      vi.spyOn(falls, 'create').mockImplementationOnce((...args) => ({ ...create(...args), record() {} }));
    }
    // FAST=1 saves the GPU a second before each saved frame and, next time, runs only those seconds on the GPU
    const inputs = [
      'SCALE',
      'QUALITY',
      'AT',
      'UNTIL',
      'VIEWS',
      'HOURS',
      'HOUR',
      'VIEW_HOLD',
      'VIEW_EVERY',
      'REPLAY_HOUR',
      'NOFALLS',
      'NOLAKES',
      'NOTES',
      'CENSUS',
      'CENSUS_BOX',
      'CENSUS_EVERY',
      'CENSUS_WAIT',
      'MAPS',
      'RIM_DUMP',
      'RIM_BOX',
    ];
    const keyed = createHash('sha256')
      .update(readFileSync(process.env.SESSION!))
      .update(JSON.stringify(inputs.map((name) => process.env[name] ?? '')))
      .digest('hex');
    const checkpoint = { name: `replay ${basename(process.env.SESSION!, '.json')} ${keyed.slice(0, 12)}`, source: import.meta.url };
    const shot = await stage(w, h, { ...QUALITY[quality], upscale, checkpoint });
    /** Runs the GPU from a second before a saved frame, under `FAST=1`, and lets it rest again once none is that near. */
    const LEAD = 1;
    let live = false;
    const near = (seconds: number) => {
      const soon = at.some((t) => seconds >= t - LEAD);
      if (soon && !live) shot.mark();
      else if (!soon && live) shot.release();
      live = soon;
    };
    const water = Number(new URLSearchParams(session.start.state.query).get('water'));
    if (water > 0) shot.scene.fluid.steps = water;
    for (let n = 0; n < 300 && !shot.scene.blocks.ready; n++) await shot.run(1);
    // NOLAKES=1 finds no lakes, where the build finds them
    if (process.env.NOLAKES === '1') (shot.scene.fluid as { findsLakes?: boolean }).findsLakes = false;
    const driver = { scene: shot.scene, run: (dt: number) => shot.run(1, dt) };
    // NOTES names a file that takes the lake's state every second, where the build finds lakes
    const lakeNotes = process.env.NOTES;
    let noted = -1;
    const frameAt = async (seconds: number) => {
      const due = at.findIndex((t) => seconds >= t - 1e-4);
      if (due < 0) return near(seconds);
      savePng(`${tag}-${at[due]}s`, w, h, await shot.pixels());
      // RIM_DUMP names a file that takes, at each saved frame, the window's columns in RIM_BOX, `x0,z0,x1,z1`:
      // their terrain ground, the ground the water sees, its depth, its depth before the last step and the flow it kept
      if (process.env.RIM_DUMP && process.env.RIM_BOX) {
        const [x0, z0, x1, z1] = process.env.RIM_BOX.split(',').map(Number) as [number, number, number, number];
        const { columns } = await shot.scene.fluid.cells.read();
        const lines = [
          `# ${at[due]} s, eye ${shot.scene.player.position.map((v) => v.toFixed(2)).join(' ')}`,
          'x z ground seen water before kept',
        ];
        for (let z = z0; z < z1; z++) {
          for (let x = x0; x < x1; x++) {
            const cell = columns[(((z % VOLUME) + VOLUME) % VOLUME) * VOLUME + (((x % VOLUME) + VOLUME) % VOLUME)]!;
            if (cell.owner.x !== x || cell.owner.y !== z) continue;
            lines.push(
              [
                x,
                z,
                shot.scene.blocks.ground(x, z),
                cell.seen,
                cell.water.toFixed(3),
                cell.before.toFixed(3),
                Math.max(cell.kept.x, cell.kept.y, cell.kept.z, cell.kept.w).toFixed(3),
              ].join(' '),
            );
          }
        }
        appendFileSync(process.env.RIM_DUMP, `${lines.join('\n')}\n`);
      }
      at.splice(due, 1);
      near(seconds);
    };
    // CENSUS names a file that takes all the water in the tiles CENSUS_BOX, `x0,z0,x1,z1`, before the
    // session, as it ends and once every tile sleeps after the views
    const box = (process.env.CENSUS_BOX ?? '330,-260,390,-170').split(',').map(Number) as unknown as Box;
    const generated = process.env.CENSUS ? await generatedIn(shot.root, box) : undefined;
    const count = async (moment: string) => {
      const lake = (shot.scene.fluid as { lake?: { ledger: object; water: number; owned: Set<number> } }).lake;
      if (generated)
        appendFileSync(
          process.env.CENSUS!,
          JSON.stringify({
            tag,
            moment,
            awake: shot.scene.fluid.pooled.awake,
            pooled: shot.scene.fluid.pooled,
            ledger: lake?.ledger,
            owned: lake?.owned.size,
            ...(await census(shot.scene, box, generated)),
          }) + '\n',
        );
    };
    await count('before');
    const notes = await replay(
      driver,
      session,
      async (_, seconds) => {
        if (lakeNotes && Math.floor(seconds) > noted) {
          noted = Math.floor(seconds);
          const lake = (
            shot.scene.fluid as {
              lake?: { members: Map<number, unknown>; owned: Set<number>; head: number; drawn: number; levelAt?(key: number): number };
            }
          ).lake;
          // Every fourth second, each member tile's place and the level it's drawn at, where the build draws levels a tile
          if (lake?.levelAt && noted % 4 === 0)
            writeFileSync(
              `${lakeNotes}.levels-${noted}.json`,
              JSON.stringify([...lake.members.keys()].map((key) => [...placeOf(key), lake.owned.has(key) ? lake.levelAt!(key) : null])),
            );
          appendFileSync(
            lakeNotes,
            `${seconds.toFixed(2)} s: ${lake ? `lake ${lake.members.size} tiles, ${lake.owned.size} owned, head ${lake.head.toFixed(3)}, drawn ${lake.drawn.toFixed(3)}` : 'no lake'}, awake ${shot.scene.fluid.pooled.awake}\n`,
          );
        }
        await frameAt(seconds);
      },
      frameAt,
      Number(process.env.UNTIL ?? Infinity),
    );
    await count('replayed');
    // VIEWS, `;`-separated `x,y,z,yaw,pitch`, are views the replay goes on to, each held VIEW_HOLD seconds, two unless given, and
    // saved as <TAG>-view<n>.png at the end, and as <TAG>-view<n>-<s>s.png every VIEW_EVERY seconds of it if given, at HOUR if given
    // HOURS, comma-separated, shoots each view at each of them in turn, as <TAG>-view<n>-h<hour>.png
    const hours = process.env.HOURS?.split(',').map(Number);
    const held = Math.round(Number(process.env.VIEW_HOLD ?? 2) * 60);
    const each = Math.round(Number(process.env.VIEW_EVERY ?? 0) * 60);
    // MAPS names files that take level 0's heights and water words after each view, and at each of its
    // VIEW_EVERY saves, with the lake's tiles, head, water and the awake tiles beside them
    const dump = async (name: string, eye: number[]) => {
      if (!process.env.MAPS) return;
      const maps = await shot.scene.terrain.maps.read();
      const origin = shot.scene.terrain.origins[0]!;
      writeFileSync(
        `${process.env.MAPS}-${name}.bin`,
        new Uint32Array([...maps.slice(0, SPAN * SPAN), ...maps.slice(WATERS, WATERS + SPAN * SPAN)]),
      );
      // And level 1's, which reaches twice as far
      writeFileSync(
        `${process.env.MAPS}-${name}.l1`,
        new Uint32Array([...maps.slice(SPAN * SPAN, 2 * SPAN * SPAN), ...maps.slice(WATERS + SPAN * SPAN, WATERS + 2 * SPAN * SPAN)]),
      );
      const lake = (
        shot.scene.fluid as {
          lake?: {
            members: Map<number, unknown>;
            owned: Set<number>;
            head: number;
            drawn: number;
            water: number;
            ledger: object;
            levelAt(key: number): number;
          };
        }
      ).lake;
      const tiles = lake
        ? [...lake.members.keys()].map((key) => [
            ...placeOf(key),
            lake.owned.has(key) ? lake.levelAt(key) : null,
            shot.scene.terrain.claimedOf(...placeOf(key)),
          ])
        : [];
      writeFileSync(
        `${process.env.MAPS}-${name}.json`,
        JSON.stringify({
          origin: [origin.x, origin.y],
          origin1: [shot.scene.terrain.origins[1]!.x, shot.scene.terrain.origins[1]!.y],
          span: SPAN,
          eye,
          head: lake?.head,
          drawn: lake?.drawn,
          water: lake?.water,
          ledger: lake?.ledger,
          awake: shot.scene.fluid.pooled.awake,
          tiles,
        }),
      );
    };
    const views = (process.env.VIEWS ?? '')
      .split(';')
      .filter(Boolean)
      .map((view) => view.split(',').map(Number));
    // A view's frames are saved every `each` and at its end; the GPU runs from LEAD seconds before each
    const saves = (frame: number) => (each > 0 && frame % each === 0) || frame === held;
    const nearSave = (frame: number) => Array.from({ length: LEAD * 60 }, (_, k) => frame + k).some(saves);
    for (const [n, [x, y, z, yaw, pitch]] of views.entries()) {
      if (!shot.scene.player.flying) shot.scene.player.toggleFlying();
      for (const at of hours ?? [process.env.HOUR ? Number(process.env.HOUR) : undefined]) {
        for (let frame = 0; frame < held; frame++) {
          if (nearSave(frame + 1) !== live) {
            if (live) shot.release();
            else shot.mark();
            live = !live;
          }
          shot.scene.player.position.splice(0, 3, x!, y!, z!);
          shot.scene.player.face(yaw!, pitch!);
          if (at !== undefined) shot.scene.day.hour = at;
          await shot.run(1, 1 / 60);
          if (each > 0 && (frame + 1) % each === 0) {
            savePng(`${tag}-view${n}-${(frame + 1) / 60}s`, w, h, await shot.pixels());
            await dump(`${n}-${(frame + 1) / 60}s`, [x!, y!, z!]);
          }
        }
        savePng(`${tag}-view${n}${hours ? `-h${at}` : ''}`, w, h, await shot.pixels());
      }
      await dump(`${n}`, [x!, y!, z!]);
    }
    if (live) shot.release();
    if (generated) {
      // CENSUS_EVERY counts again every that many seconds of the wait, CENSUS_WAIT seconds at most
      const every = Number(process.env.CENSUS_EVERY ?? 0) * 60;
      const wait = Number(process.env.CENSUS_WAIT ?? 240) * 60;
      for (let n = 0; n < wait && (shot.scene.fluid.pooled.awake > 0 || shot.scene.blocks.working); n++) {
        await shot.run(1);
        if (every > 0 && (n + 1) % every === 0) await count(`wait ${(n + 1) / 60} s`);
      }
      await shot.run(120);
      await count('settled');
    }
    for (let n = 0; n < 900 && shot.scene.blocks.working; n++) await shot.run(1);
    notes.push(`bricks ${storeHash(shot.scene.blocks.bricks)} at revision ${shot.scene.blocks.bricks.revision}`);
    writeFileSync(outputPath(`${tag}.txt`), notes.join('\n'));
    if (lakeNotes) appendFileSync(lakeNotes, notes.join('\n') + '\n');
    await shot.destroy();
  },
  3_600_000,
);
