import { readFileSync, writeFileSync } from 'node:fs';
import { expect, it } from 'vitest';
import { planOf, type Tick } from '../../src/tools/brushes.ts';
import { laidOf } from '../../src/world/cells.ts';
import type { Session } from '../../src/app/session.ts';
import { laidFaces } from '../ghostref.ts';
import { replay } from '../replay.ts';
import { outputPath, stage } from '../shoot.ts';

/**
 * Replays a session file, `SESSION=<file>`, through tests/replay.ts, with each recorded stroke held as the
 * page held it: a brush act presses the brush with the act's settings, a lift lifts it, and every
 * frame the scene's own `ticks` make the stroke's ticks after the frame, as the page does, which
 * then go in. In each frame ticks go in, the plan the ghost was built from must be the plan of
 * all of them, field for field, each tick's centre and square among them; and a land stroke's
 * ghost must have the faces of the cells the frame's ticks change, as rc 937a1d6's `lay` would
 * have laid them on the CPU, applied in order. Writes shots/generated/ghostreplay.txt.
 */

it.skipIf(!process.env.SESSION)(
  'shows each held tick in the frame it goes in',
  async () => {
    const whole = JSON.parse(readFileSync(process.env.SESSION!, 'utf8')) as Session;
    // The brush acts all come before the recording: replay up to a second after the last of them
    const last = Math.max(
      ...whole.acts.filter((done) => ('command' in done ? done.command === 'tick' : done.act === 'brush')).map((done) => done.time),
    );
    const session: Session = {
      ...whole,
      frames: 0,
      path: [],
      acts: whole.acts.filter((done) => done.time <= last + 1),
      start: { ...whole.start, time: last + 1 },
    };
    const shot = await stage(640, 360);
    const { scene } = shot;
    for (let n = 0; n < 300 && !scene.blocks.ready; n++) await shot.run(1);
    const { brushes } = scene;
    const apply = brushes.apply.bind(brushes);
    const recorded: Tick[] = [];
    let pressed = '';
    const lift = brushes.lift.bind(brushes);
    brushes.lift = () => {
      pressed = '';
      lift();
    };
    // A recorded act presses its stroke, unless that stroke is held; the scene makes its ticks
    brushes.apply = (tick: Tick) => {
      recorded.push(tick);
      const key = `${tick.brush} ${tick.inverse} ${tick.radius} ${tick.strength}`;
      if (brushes.stroking && pressed === key) return true;
      if (brushes.brush !== tick.brush) brushes.choose(tick.brush);
      brushes.setRadius(tick.radius);
      for (let n = 0; n < 8 && Math.abs(brushes.strength - tick.strength) > 1e-6; n++)
        brushes.turn(brushes.strength > tick.strength ? -1 : 1, 'strength', true);
      brushes.press(tick.inverse);
      pressed = key;
      return true;
    };
    const rows: string[] = [];
    const made: Tick[] = [];
    const tally = {
      frames: 0,
      ticks: 0,
      planned: 0,
      faced: 0,
      landFrames: 0,
      faces: 0,
      missing: 0,
      extra: 0,
      water: 0,
      waterFaces: 0,
      fill: 0,
      pastWant: 0,
      pastGot: 0,
      unshaped: 0,
    };
    type Plan = ReturnType<typeof planOf>;
    const vectors = (a: Plan, b: Plan, pick: (plan: Plan) => readonly number[]) => pick(a).every((value, n) => value === pick(b)[n]);
    const same = (a: Plan, b: Plan) =>
      (['tool', 'inverse', 'kind', 'reach2', 'reach', 'count'] as const).every((field) => a[field] === b[field]) &&
      vectors(a, b, (plan) => [...plan.low, ...plan.high]) &&
      Array.from({ length: a.count }, (_, n) => n).every((n) =>
        vectors(a, b, (plan) => [...plan.steps[n]!.centre, ...plan.steps[n]!.columns]),
      );
    const told = (plan: Plan | undefined) =>
      plan ? `${plan.count} ticks, first ${[...plan.steps[0]!.centre].join(',')} reach ${plan.reach} inv${plan.inverse}` : 'none';
    let clock = 0;
    const { blocks } = scene;
    const corners: string[] = [];
    const run = async (dt: number) => {
      await shot.run(1, dt);
      clock += dt;
      corners.push(blocks.corner.join(','));
      if (corners.length > 8) corners.shift();
      if (!brushes.on) return;
      const plan = brushes.plan;
      const ticks = brushes.ticks(dt, laidOf(scene.selected));
      if (ticks.length > 0) {
        const tick = ticks.at(-1)!;
        tally.frames++;
        tally.ticks += ticks.length;
        made.push(...ticks);
        const t = tick.target;
        const head = `${clock.toFixed(2)} s ${tick.brush}${tick.inverse ? '-' : '+'}r${tick.radius.toFixed(1)} ${t.x},${t.y},${t.z} n${t.nx}${t.ny}${t.nz} ×${ticks.length}`;
        if (tick.brush === 'fill') {
          tally.fill++;
          rows.push(`${head}: fill, no plan while pressed; ${brushes.ghostFaces} level faces`);
        } else {
          const want = planOf(ticks, brushes.land.player());
          const matched = !!plan && same(plan, want);
          if (matched) tally.planned++;
          const drawn = (await brushes.ghostRead()).map(([x, y, z, w]) => `${x},${y},${z},${w}`);
          if (tick.brush === 'water') {
            tally.water++;
            tally.waterFaces += drawn.length > 0 ? 1 : 0;
            rows.push(`${head}: plan ${matched ? 'matches' : `differs (${told(plan)} against ${told(want)})`}, ${drawn.length} faces`);
          } else {
            tally.landFrames++;
            // Past the volume both read the maps' heights, the CPU as last read back and the GPU live: counted apart
            const inside = (face: string) => {
              const [x, , z] = face.split(',').map(Number) as [number, number, number];
              return blocks.holds(x, z);
            };
            const all = laidFaces(ticks, brushes.land);
            const expected = all.filter(inside);
            const past = { want: all.length - expected.length, got: drawn.filter((face) => !inside(face)).length };
            tally.pastWant += past.want;
            tally.pastGot += past.got;
            drawn.splice(0, drawn.length, ...drawn.filter(inside));
            const got = new Set(drawn);
            const wanted = new Set(expected);
            const missing = expected.filter((face) => !got.has(face)).length;
            const extra = drawn.filter((face) => !wanted.has(face)).length;
            // A face's side and tone, without its outline, which reads the neighbours past the volume too
            const shape = (face: string) => {
              const [x, y, z, code] = face.split(',').map(Number) as [number, number, number, number];
              return `${x},${y},${z},${code & 63}`;
            };
            const shapes = new Set(drawn.map(shape));
            tally.unshaped += expected.filter((face) => !shapes.has(shape(face))).length;
            tally.faces += expected.length;
            tally.missing += missing;
            tally.extra += extra;
            if (missing === 0) tally.faced++;
            else {
              const cells = (faces: string[]) => new Set(faces.map((face) => face.split(',').slice(0, 3).join(',')));
              const [gotCells, wantCells] = [cells(drawn), cells(expected)];
              const lost = [...wantCells].filter((cell) => !gotCells.has(cell));
              const added = [...gotCells].filter((cell) => !wantCells.has(cell));
              rows.push(
                `  corner ${blocks.corner.join(',')} (frames before: ${corners.slice(-4).join(' | ')}) · cells missing ${lost.length}, extra ${added.length}`,
              );
              rows.push(
                `  missing ${expected
                  .filter((face) => !got.has(face))
                  .slice(0, 8)
                  .join(' ')}`,
              );
              rows.push(
                `  extra ${drawn
                  .filter((face) => !wanted.has(face))
                  .slice(0, 8)
                  .join(' ')}`,
              );
              const ys = lost.map((cell) => Number(cell.split(',')[1]));
              rows.push(
                `  missing cells y ${Math.min(...ys)}..${Math.max(...ys)}; x ${Math.min(...lost.map((c) => Number(c.split(',')[0])))}..${Math.max(...lost.map((c) => Number(c.split(',')[0])))}; z ${Math.min(...lost.map((c) => Number(c.split(',')[2])))}..${Math.max(...lost.map((c) => Number(c.split(',')[2])))}`,
              );
            }
            rows.push(
              `${head}: plan ${matched ? 'matches' : `differs (${told(plan)} against ${told(want)})`}, ${expected.length} faces, ${missing} missing, ${extra} extra`,
            );
          }
        }
      }
      for (const tick of ticks) apply(tick);
    };
    const notes = await replay({ scene, run }, session);
    // How the ticks the scene made compare with the ones the page made
    const keyOf = (tick: Tick) => `${tick.brush} ${tick.inverse} ${tick.target.x},${tick.target.y},${tick.target.z}`;
    const recordedKeys = new Set(recorded.map(keyOf));
    const shared = made.filter((tick) => recordedKeys.has(keyOf(tick))).length;
    const summary = [
      `replay · ${recorded.length} recorded brush acts, ${made.length} ticks made by the scene (${shared} at a recorded act's target)`,
      `${tally.frames} frames ticks went in (${tally.ticks} ticks)`,
      `plan matches the frame's ticks, every field of every tick: ${tally.planned} of ${tally.frames - tally.fill}`,
      `land ticks: ${tally.faced} of ${tally.landFrames} with every face · ${tally.faces} faces in the volume, ${tally.missing} missing, ${tally.extra} extra, ${tally.unshaped} missing a face of the side and tone · past the volume: ${tally.pastWant} faces on the CPU's maps, ${tally.pastGot} on the GPU's`,
      `water ticks: ${tally.waterFaces} of ${tally.water} with faces · fill presses: ${tally.fill}`,
      '',
    ];
    writeFileSync(
      outputPath('ghostreplay.txt'),
      [...summary, ...rows, '', ...notes.filter((note) => note.includes('against'))].join('\n') + '\n',
    );
    shot.destroy();
    expect(tally.planned).toBe(tally.frames - tally.fill);
    expect(tally.unshaped).toBe(0);
  },
  1_800_000,
);
