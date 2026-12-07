import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { PNG } from 'pngjs';
import { it } from 'vitest';
import { VOLUME } from '../../src/world/cells.ts';
import type { Session } from '../../src/app/session.ts';
import { replay } from '../replay.ts';
import { stage } from '../shoot.ts';

/**
 * Replays the owner's terraced-slope session, `SESSION`, and saves under `OUT/<LABEL>/`: every
 * `EVERY`th frame of the recorded flight as `flight-<n>.png`, then each view of `VIEWS`, as
 * `x,y,z,yaw,pitch` joined by `;`, after `SETTLE` frames, as `view-<k>.png`. `SCALE` shrinks the
 * page's size. `FREEZE=1` stops the water as the flight begins; `HOLD_AT=<n>` keeps the eye at the
 * recorded frame `n`'s pose from then on, so what still changes is the water's. `DUMP=x0,z0,x1,z1`
 * writes, beside each view, the ground, water as drawn and most sent across a side of those columns.
 */
const SESSION = process.env.SESSION;
const OUT = process.env.OUT ?? new URL('../../shots/stairs/', import.meta.url).pathname;
const LABEL = process.env.LABEL ?? 'base';
const EVERY = Number(process.env.EVERY ?? 2);
const SCALE = Number(process.env.SCALE ?? 0.5);
const SETTLE = Number(process.env.SETTLE ?? 30);
/** Frames shot after each view, one a frame, to see what changes from one to the next. */
const FRAMES = Number(process.env.FRAMES ?? 0);
const DUMP = process.env.DUMP?.split(',').map(Number);
const VIEWS = (process.env.VIEWS ?? '')
  .split(';')
  .filter(Boolean)
  .map((view) => view.split(',').map(Number) as [number, number, number, number, number]);

it.skipIf(!SESSION)(
  'replays the terraced slope',
  async () => {
    const session = JSON.parse(readFileSync(SESSION!, 'utf8')) as Session;
    if (process.env.HOLD_AT) {
      const width = session.fields.length;
      const from = Number(process.env.HOLD_AT);
      const kept = ['eyeX', 'eyeY', 'eyeZ', 'playerX', 'playerY', 'playerZ', 'playerYaw', 'playerPitch'].map((field) =>
        session.fields.indexOf(field as Session['fields'][number]),
      );
      for (let n = from + 1; n < session.frames; n++) for (const k of kept) session.path[n * width + k] = session.path[from * width + k]!;
    }
    const { width, height, devicePixelRatio, upscale } = session.start.state.page;
    const [w, h] = [Math.round(width * devicePixelRatio * SCALE), Math.round(height * devicePixelRatio * SCALE)];
    const dir = `${OUT}/${LABEL}/`;
    mkdirSync(dir, { recursive: true });
    const shot = await stage(w, h, { upscale, seeded: true });
    const save = async (name: string) => {
      const png = new PNG({ width: w, height: h });
      png.data.set(await shot.pixels());
      writeFileSync(`${dir}${name}.png`, PNG.sync.write(png));
    };
    for (let n = 0; n < 300 && !shot.scene.blocks.ready; n++) await shot.run(1);
    const notes: string[] = [];
    const driver = { scene: shot.scene, run: (dt: number) => shot.run(1, dt) };
    notes.push(
      ...(await replay(driver, session, async (row, seconds, index) => {
        if (index === 0 && process.env.FREEZE === '1') shot.scene.freezeWater();
        if (index % EVERY === 0) await save(`flight-${String(index).padStart(4, '0')}`);
        if (index % 30 === 0)
          notes.push(
            `${seconds.toFixed(2)} s: falls ${shot.scene.stats().falls.listed}, recorded ${row.falls}, eye ${shot.scene.player.position.map((v) => v.toFixed(1)).join(',')}`,
          );
      })),
    );
    const { player } = shot.scene;
    for (const [k, [x, y, z, yaw, pitch]] of VIEWS.entries()) {
      for (let n = 0; n < SETTLE; n++) {
        player.velocity.fill(0);
        player.position.splice(0, 3, x, y, z);
        player.face(yaw, pitch);
        await shot.run(1);
      }
      await save(`view-${k}`);
      for (let f = 1; f <= FRAMES; f++) {
        player.velocity.fill(0);
        player.position.splice(0, 3, x, y, z);
        player.face(yaw, pitch);
        await shot.run(1);
        await save(`view-${k}-${f}`);
      }
      if (DUMP) {
        const { columns } = await shot.scene.fluid.cells.read();
        const lines = ['x z ground water before sent'];
        for (let z = DUMP[1]!; z <= DUMP[3]!; z++) {
          for (let x = DUMP[0]!; x <= DUMP[2]!; x++) {
            const cell = columns[(((z % VOLUME) + VOLUME) % VOLUME) * VOLUME + (((x % VOLUME) + VOLUME) % VOLUME)]!;
            if (cell.owner.x !== x || cell.owner.y !== z) continue;
            const sent = Math.max(cell.kept.x, cell.kept.y, cell.kept.z, cell.kept.w);
            lines.push([x, z, shot.scene.blocks.ground(x, z), cell.water.toFixed(3), cell.before.toFixed(3), sent.toFixed(3)].join(' '));
          }
        }
        writeFileSync(`${dir}view-${k}-columns.txt`, lines.join('\n'));
      }
    }
    writeFileSync(`${dir}notes.txt`, notes.join('\n'));
    shot.destroy();
  },
  3_600_000,
);
