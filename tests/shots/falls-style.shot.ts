import { mkdirSync, writeFileSync } from 'node:fs';
import { PNG } from 'pngjs';
import { it, vi } from 'vitest';
import { VOLUME } from '../../src/world/cells.ts';
import * as falls from '../../src/water/falls.ts';
import { SPAWN } from '../../src/app/scene.ts';
import { fallsStyleBench } from '../bench.ts';
import { stage } from '../shoot.ts';

/**
 * The falls' style bench, seeded, 1600×900: each pose of `POSES` at each hour of `HOURS`, saved as
 * `OUT/<pose>-<day|dusk|night>.png`. Every variant renders at exactly these poses and frames. A–E are
 * shot first; the bench then builds the diagonal stair and shoots F, then the full-strength falls
 * and shoots G, H and H2, then a river for R, then a second diagonal stair under a flow that drowns its steps for S, then a terraced slope for T1 and T2, so each later piece leaves the poses before it as
 * they were. `ONLY` names the poses to save, comma-separated, and `WHEN` one of `day`, `dusk` or `night`;
 * the rest still run, up to the last piece `ONLY` needs. `DUMP=1` also writes `OUT/columns.txt`,
 * the ground, water and most
 * sent across a side of the cascade's middle column and each drop's, and `OUT/columns-F.txt` and
 * `OUT/columns-GHH2.txt` and `OUT/columns-S.txt` for the later pieces. `TIME=<frames>` times poses A, F, G, H, R and S by day instead,
 * in three rounds each, into `OUT/timing.txt`, at `SIZE`, such as `2560x1440`, if given; `NOFALLS=1` lists no falls, for the frame without them.
 */
const OUT = process.env.OUT ?? new URL('../../shots/generated/falls-style/', import.meta.url).pathname;
const ONLY = process.env.ONLY?.split(',');
const WHEN = process.env.WHEN;
const TIME = Number(process.env.TIME ?? 0);
const [WIDTH, HEIGHT] = (process.env.SIZE?.split('x').map(Number) ?? [1600, 900]) as [number, number];

const HOURS = { day: 14, dusk: 18.4, night: 23 } as const;

/** Where each pose's eye stands and what it looks at, in cells from the bench's corner and floor. */
const POSES = {
  // A cascade down eight one-cell steps, front-on, a little above, as the owner's terraced slope
  A: { eye: [10, 8.5, -2], at: [10, 4.5, 11] },
  // The same cascade from its open right side
  B: { eye: [23, 6.5, 7], at: [13, 4.5, 12] },
  // An eleven-cell drop, front three-quarter
  C: { eye: [22, 9, 0], at: [32, 6, 13] },
  // The tall drop from the side
  D: { eye: [45, 6.5, 9.5], at: [32, 6, 12.5] },
  // A two-cell drop into a pool, close
  E: { eye: [51, 3.5, 7], at: [54, 2, 12] },
  // The diagonal stair, built once A–E are shot, from past its pool's left, looking up it
  F: { eye: [82, 6, 0], at: [76, 4, 16] },
  // Full strength, built once F is shot: a fall eight wide off a lake ten cells up, front three-quarter
  G: { eye: [99, 9, -5], at: [107, 7, 13] },
  // and a cascade eight wide down eight one-cell steps from a lake, front three-quarter from its right
  H: { eye: [134, 9, -3], at: [127, 4.5, 11] },
  // The same cascade from its side, over its curb, to judge how far its falls throw
  H2: { eye: [137, 7, 5], at: [127, 3, 10] },
  // A river on gentle ground, built once H is shot, from its foot up to the small rapid where its bed steps down
  R: { eye: [154, 6, -12], at: [154, 2.5, 9] },
  // A second diagonal stair under a flow that drowns its steps, built once R is shot, from over its pool looking up it
  S: { eye: [190, 11, 1], at: [180, 4, 16] },
  // A wide cascade down twelve one-cell terraces, dry terraces at both sides, built once S is shot:
  // close from the front at step height, as the owner's close shot,
  T1: { eye: [227, 12, -2], at: [233, 11.5, 14] },
  // and from above its foot, as his wide shot
  T2: { eye: [250, 25, -10], at: [232, 10, 10] },
} as const satisfies Record<string, { eye: readonly number[]; at: readonly number[] }>;
/** Poses of what the bench builds once the poses before are shot, in the order it builds them. */
const LATE = [['F'], ['G', 'H', 'H2'], ['R'], ['S'], ['T1', 'T2']] as const;

it('shoots the falls style bench', async () => {
  mkdirSync(OUT, { recursive: true });
  if (process.env.NOFALLS === '1') {
    const create = falls.create;
    vi.spyOn(falls, 'create').mockImplementationOnce((...args) => ({
      ...create(...args),
      record(frame) {
        const pass = frame.encoder.beginComputePass();
        args[1].recordQuads(pass);
        pass.end();
      },
    }));
  }
  const shot = await stage(WIDTH, HEIGHT, {
    upscale: 1,
    smooth: false,
    seeded: true,
    // FAST=1 saves the GPU at each saved picture's frames and, next time, runs only those on the GPU
    ...(TIME === 0 && process.env.DUMP !== '1'
      ? {
          checkpoint: {
            name: `falls-style ${ONLY ?? 'all'} ${WHEN ?? 'all'} ${WIDTH}x${HEIGHT}${process.env.NOFALLS === '1' ? ' nofalls' : ''}`,
            source: import.meta.url,
          },
        }
      : {}),
  });
  try {
    const { scene } = shot;
    const { player, blocks } = scene;
    scene.freezeHour();
    scene.day.hour = HOURS.day;
    const [sx, , sz] = SPAWN.position;
    player.toggleFlying();
    player.position.splice(0, 3, sx, 120, sz);
    for (let n = 0; n < 300 && !(blocks.ready && blocks.ground(Math.floor(sx), Math.floor(sz)) > 0); n++) await shot.run(1);
    // The land's trees grow in after the ground arrives; the bench clears them once they stand
    player.position.splice(0, 3, Math.floor(sx) - 40, 120, Math.floor(sz) - 30);
    await shot.run(240);
    const bench = fallsStyleBench(blocks, scene.fluid, Math.floor(sx) - 70, Math.floor(sz) - 44);
    const stand = (pose: keyof typeof POSES) => {
      const eye = bench.at(...(POSES[pose].eye as [number, number, number]));
      const at = bench.at(...(POSES[pose].at as [number, number, number]));
      const [dx, dy, dz] = [eye[0] - at[0], eye[1] - at[1], eye[2] - at[2]];
      player.velocity.fill(0);
      player.face(Math.atan2(dx, dz), -Math.atan2(dy, Math.hypot(dx, dz)));
      player.position.splice(0, 3, eye[0], eye[1] - (player.eye[1] - player.position[1]!), eye[2]);
    };
    // The water finds its way down the bench, the eye over the cascade
    for (let n = 0; n < 50; n++) {
      stand('A');
      await shot.run(30);
    }
    const dump = async (name: string, line: (column: (dx: number, dz: number) => void) => void) => {
      const { columns } = await scene.fluid.cells.read();
      const spent = await scene.fluid.energies.read();
      const foam = await scene.fluid.foams.read();
      const lines = ['x z ground water sent spent foam'];
      const column = (dx: number, dz: number) => {
        const [cx, , cz] = bench.at(dx, 0, dz + 0.5).map(Math.floor) as [number, number, number];
        const cell = columns[(((cz % VOLUME) + VOLUME) % VOLUME) * VOLUME + (((cx % VOLUME) + VOLUME) % VOLUME)]!;
        if (cell.owner.x !== cx || cell.owner.y !== cz) return void lines.push(`${dx} ${dz} outside the window`);
        const sent = Math.max(cell.kept.x, cell.kept.y, cell.kept.z, cell.kept.w);
        const slot = (((cz % VOLUME) + VOLUME) % VOLUME) * VOLUME + (((cx % VOLUME) + VOLUME) % VOLUME);
        lines.push(
          [
            dx,
            dz,
            blocks.ground(cx, cz) - bench.floor,
            cell.water.toFixed(3),
            sent.toFixed(3),
            spent[slot]!.toFixed(2),
            foam[slot]!.toFixed(2),
          ].join(' '),
        );
      };
      line(column);
      writeFileSync(`${OUT}${name}.txt`, lines.join('\n'));
    };
    if (process.env.DUMP === '1') {
      await dump('columns', (column) => {
        for (let dz = 2; dz < 20; dz++) column(10, dz);
        for (let dz = 2; dz < 18; dz++) column(17, dz);
        for (let dz = 10; dz < 18; dz++) column(32, dz);
        for (let dz = 8; dz < 16; dz++) column(54, dz);
      });
    }
    const timings: string[] = [];
    const time = async (pose: keyof typeof POSES) => {
      const rounds: number[] = [];
      for (let round = 0; round < 3; round++) {
        stand(pose);
        await shot.run(30);
        rounds.push(await shot.busy(TIME));
      }
      const label = process.env.NOFALLS === '1' ? 'no falls' : 'falls';
      timings.push(
        `${label} ${pose} day: ${rounds.map((ms) => ms.toFixed(2)).join(' ')} ms a frame, ${WIDTH}×${HEIGHT}, ${scene.stats().falls.listed} falls listed`,
      );
      writeFileSync(`${OUT}timing${process.env.NOFALLS === '1' ? '-nofalls' : ''}.txt`, `${timings.join('\n')}\n`);
    };
    if (TIME > 0) await time('A');
    // Every pose runs its frames whether saved or not, so each sees the same water and time in any run;
    // the bench stops once it has saved every picture asked for
    let left = (ONLY ?? Object.keys(POSES)).filter((pose) => pose in POSES).length * (WHEN ? 1 : Object.keys(HOURS).length);
    const shoot = async (poses: (keyof typeof POSES)[]) => {
      for (const [when, hour] of Object.entries(HOURS)) {
        scene.day.hour = hour;
        for (const pose of poses) {
          const saved = !(WHEN && WHEN !== when) && !(ONLY && !ONLY.includes(pose));
          if (saved) shot.mark();
          stand(pose);
          scene.settle();
          for (let n = 0; n < 60; n++) {
            stand(pose);
            await shot.run(1);
          }
          if (!saved) continue;
          const png = new PNG({ width: WIDTH, height: HEIGHT });
          png.data.set(await shot.pixels());
          shot.release();
          writeFileSync(`${OUT}${pose}-${when}.png`, PNG.sync.write(png));
          if (--left === 0) return;
        }
      }
    };
    const late = LATE.flat() as readonly string[];
    if (TIME === 0) await shoot((Object.keys(POSES) as (keyof typeof POSES)[]).filter((pose) => !late.includes(pose)));
    if (left === 0) return;
    // Each later piece goes in once the poses before are shot, and its water finds its way down by day
    for (const [n, poses] of LATE.entries()) {
      if (
        ONLY &&
        !ONLY.some((pose) =>
          LATE.slice(n)
            .flat()
            .includes(pose as never),
        )
      )
        return;
      [bench.diagonal, bench.intense, bench.river, bench.sunken, bench.terraces][n]!();
      scene.day.hour = HOURS.day;
      for (let k = 0; k < 50; k++) {
        stand(poses[0]);
        await shot.run(30);
      }
      if (process.env.DUMP === '1') {
        await dump(`columns-${poses.join('')}`, (column) => {
          // Down the middle of the diagonal stair, a cell along x then a cell towards the front
          if (n === 0 || n === 3) for (let k = -2; k < 20; k++) column((n === 0 ? 72 : 178) + Math.floor(k / 2), 20 - Math.ceil(k / 2));
          // Down the wide fall's middle and across its lip, then down the full-strength cascade's middle
          else if (n === 1) {
            for (let dz = 10; dz < 22; dz++) column(107, dz);
            for (let dx = 101; dx < 113; dx++) column(dx, 14);
            for (let dz = 4; dz < 22; dz++) column(127, dz);
          }
        });
      }
      if (TIME === 0) {
        await shoot([...poses]);
        if (left === 0) return;
      } else for (const pose of poses) if (pose !== 'H2') await time(pose);
    }
  } finally {
    await shot.destroy();
  }
}, 900_000);
