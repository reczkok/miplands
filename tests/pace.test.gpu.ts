import { expect, it } from 'vitest';
import { Kind, VOLUME } from '../src/cells.ts';
import type { Loam } from '../src/scene.ts';
import { landed } from './shoot.ts';

/** A channel's inside, its length along x and its width along z, and how high its walls stand over its floor. */
const LONG = 48;
const WIDE = 2;
const WALLS = 4;
/** The seconds a pour runs into a channel's first column, in cells a second, and the seconds of water read after it began. */
const POURED = 0.5;
const RATES = { water: 36, lava: 12 };
const SECONDS = [0.25, 0.5, 1, 2, 3];

/**
 * Walls a channel of stone at `x, z` with its floor at `floor`, one cell of stone thick all round,
 * the ground under it filled up to the floor, so every channel holds the same water the same way.
 */
function channel(loam: Loam, x: number, z: number, floor: number) {
  for (let cz = z - 1; cz <= z + WIDE; cz++) {
    for (let cx = x - 1; cx <= x + LONG; cx++) {
      const wall = cx < x || cz < z || cx >= x + LONG || cz >= z + WIDE;
      for (let y = loam.blocks.ground(cx, cz) - 1; y < floor + WALLS + 2; y++) loam.put(cx, y, cz, y < floor || (wall && y < floor + WALLS) ? Kind.stone : Kind.air);
    }
  }
}

/** The fluid along a channel, summed across its width, column by column from its poured end. */
async function along(loam: Loam, x: number, z: number, of: 'water' | 'lava') {
  const columns = (await loam.fluid.cells.read()).columns;
  const at = (cx: number, cz: number) => columns[(((cz % VOLUME) + VOLUME) % VOLUME) * VOLUME + (((cx % VOLUME) + VOLUME) % VOLUME)]!;
  return Array.from({ length: LONG }, (_, i) => Array.from({ length: WIDE }, (_, j) => at(x + i, z + j)[of]).reduce((a, b) => a + b, 0));
}

/** The middle of a profile's mass, in columns from the poured end, its total and how far its front reached, the last column over a film. */
function shapeOf(profile: number[]) {
  const total = profile.reduce((a, b) => a + b, 0);
  const middle = profile.reduce((sum, amount, i) => sum + amount * (i + 0.5), 0) / Math.max(total, 1e-9);
  const front = profile.findLastIndex((amount) => amount > 0.04) + 1;
  return { total, middle, front };
}

/**
 * At every Water setting the water and lava run at the same pace: a pour into a walled channel
 * spreads as far after the same seconds at 1, 2 and 4 steps a 60th of a second, the finer steps
 * changing the shape by under a tenth of what was poured.
 */
it('spreads a pour the same in the same seconds at every Water setting', async () => {
  const shot = await landed(160, 90);
  const { loam } = shot;
  const [px, , pz] = loam.player.position.map(Math.floor) as [number, number, number];
  const settings = [1, 2, 4] as const;
  const kinds = ['water', 'lava'] as const;
  // A channel each setting and fluid, side by side past the player on dry land, so one scene runs them all
  const across = settings.length * kinds.length * (WIDE + 4);
  const columns = (await loam.fluid.cells.read()).columns;
  const wet = (cx: number, cz: number) => {
    const cell = columns[(((cz % VOLUME) + VOLUME) % VOLUME) * VOLUME + (((cx % VOLUME) + VOLUME) % VOLUME)]!;
    return cell.water > 0.02 || cell.lava > 0;
  };
  const corners = [[4, -across / 2], [-4 - LONG, -across / 2], [-LONG / 2, 4], [-LONG / 2, -4 - across]].map(([dx, dz]) => [px + dx!, pz + dz!] as const);
  const [x0, z0] = corners.find(([x, z]) => {
    for (let cz = z - 1; cz <= z + across; cz++) for (let cx = x - 1; cx <= x + LONG; cx++) if (wet(cx, cz)) return false;
    return true;
  })!;
  let floor = 0;
  for (let cz = z0 - 1; cz <= z0 + across; cz++) for (let cx = x0 - 1; cx <= x0 + LONG; cx++) floor = Math.max(floor, loam.blocks.ground(cx, cz) + 1);
  const placed = settings.flatMap((speed, n) => kinds.map((kind, k) => ({ speed, kind, x: x0, z: z0 + (n * kinds.length + k) * (WIDE + 4) })));
  for (const { x, z } of placed) channel(loam, x, z, floor);
  await shot.run(30);
  for (const { kind, x, z } of placed) expect(Math.max(...(await along(loam, x, z, kind))), `${kind} channel dry before its pour`).toBe(0);

  const found = new Map<string, { seconds: number; profile: number[] }[]>();
  for (const speed of settings) {
    loam.fluid.steps = speed;
    const mine = placed.filter((one) => one.speed === speed);
    for (const { kind, x, z } of mine) loam.fluid.pour(x + 0.5, z + 1.5, { seconds: POURED, [kind]: RATES[kind], y: floor + 0.5 });
    let ran = 0;
    for (const seconds of SECONDS) {
      await shot.run(Math.round((seconds - ran) * 60));
      ran = seconds;
      for (const { kind, x, z } of mine) {
        const list = found.get(`${kind} ${speed}`) ?? [];
        list.push({ seconds, profile: await along(loam, x, z, kind) });
        found.set(`${kind} ${speed}`, list);
      }
    }
  }

  const lines: string[] = [];
  for (const kind of kinds) {
    for (const [s, seconds] of SECONDS.entries()) {
      const base = found.get(`${kind} 1`)![s]!.profile;
      const one = shapeOf(base);
      for (const speed of settings) {
        const profile = found.get(`${kind} ${speed}`)![s]!.profile;
        const shape = shapeOf(profile);
        const apart = profile.reduce((sum, amount, i) => sum + Math.abs(amount - base[i]!), 0) / Math.max(one.total, 1e-9);
        lines.push(`${kind} ${seconds}s ${speed}×: total ${shape.total.toFixed(2)} middle ${shape.middle.toFixed(2)} front ${shape.front} apart ${(apart * 100).toFixed(1)}%`);
        expect.soft(Math.abs(shape.total - one.total), `${kind} ${seconds}s ${speed}× total`).toBeLessThan(0.02 * one.total + 0.01);
        expect.soft(Math.abs(shape.middle - one.middle), `${kind} ${seconds}s ${speed}× middle`).toBeLessThan(0.5);
        expect.soft(Math.abs(shape.front - one.front), `${kind} ${seconds}s ${speed}× front`).toBeLessThanOrEqual(1);
        expect.soft(apart, `${kind} ${seconds}s ${speed}× shape`).toBeLessThan(0.1);
      }
    }
  }
  console.log(lines.join('\n'));
  shot.destroy();
}, 300_000);
