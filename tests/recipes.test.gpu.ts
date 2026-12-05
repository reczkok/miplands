import { expect, it } from 'vitest';
import { Kind } from '../src/world/cells.ts';
import { BENCH } from '../src/world/recipes.ts';
import { landed } from './shoot.ts';

/** The cells of `kinds` in a recipe tree's box over the ground its foot stands on, and the grove wood within its cleared reach. */
const count = (shot: Awaited<ReturnType<typeof landed>>, id: number, kinds: readonly number[]) => {
  const { blocks, terrain } = shot.scene;
  const row = terrain.recipes.rows[id]!;
  const [fx, fz] = [row.foot.x, row.foot.z];
  const foot = blocks.ground(fx, fz);
  let own = 0;
  let grove = 0;
  for (let z = fz - row.clear; z <= fz + row.clear; z++) {
    for (let x = fx - row.clear; x <= fx + row.clear; x++) {
      const near = Math.hypot(x - fx, z - fz) < row.clear - 3;
      const boxed = x - fx >= row.low.x && x - fx < row.high.x && z - fz >= row.low.z && z - fz < row.high.z;
      for (let y = foot + row.low.y; y < foot + row.high.y; y++) {
        const kind = blocks.get(x, y, z);
        if (boxed && kinds.includes(kind)) own++;
        if (near && (kind === Kind.wood || kind === Kind.bark)) grove++;
      }
    }
  }
  return { own, grove };
};

/** Stands the eye over x, z until the volume holds the land there. */
const standAt = async (shot: Awaited<ReturnType<typeof landed>>, x: number, z: number) => {
  const { player, blocks } = shot.scene;
  player.position.splice(0, 3, x, 120, z);
  for (let n = 0; n < 600 && !(blocks.ready && blocks.holds(x, z) && blocks.ground(x, z) > 0); n++) await shot.run(1);
  await shot.run(20);
};

it('grows every bench tree on the ground at its foot', async () => {
  const shot = await landed(320, 180, { treeBench: true });
  shot.scene.player.toggleFlying();
  const bark = { oak: Kind.oakBark, giant: Kind.giantBark, palm: Kind.palmBark, spire: Kind.oakBark } as const;
  const bare: number[] = [];
  for (const [id, tree] of BENCH.entries()) {
    await standAt(shot, ...tree.at);
    if (count(shot, id, [bark[tree.species]]).own === 0) bare.push(id);
  }
  expect(bare).toEqual([]);
  shot.destroy();
}, 240_000);

it('keeps a recipe tree and its cleared grove through edits beside it and a refill', async () => {
  const shot = await landed(320, 180, { treeBench: true });
  shot.scene.player.toggleFlying();
  const oak = 0;
  const [x, z] = BENCH[oak]!.at;
  await standAt(shot, x, z);
  const before = count(shot, oak, [Kind.oakBark]);
  expect(before.own).toBeGreaterThan(30);
  expect(before.grove).toBe(0);
  // Blocks laid and dug in a ring round the foot
  const { blocks } = shot.scene;
  for (let n = 0; n < 12; n++) {
    const [cx, cz] = [x + Math.round(Math.cos(n) * (5 + (n % 4))), z + Math.round(Math.sin(n) * (5 + (n % 4)))];
    const ground = blocks.ground(cx, cz);
    shot.scene.put(cx, ground, cz, n % 2 ? Kind.stone : Kind.air);
    if (n % 2 === 0) shot.scene.put(cx, ground - 1, cz, Kind.air);
  }
  await shot.run(30);
  expect(count(shot, oak, [Kind.oakBark])).toEqual(before);
  // Away until the volume lets the bench go, and back until it fills it again
  await standAt(shot, x + 600, z);
  await standAt(shot, x, z);
  expect(count(shot, oak, [Kind.oakBark])).toEqual(before);
  shot.destroy();
}, 240_000);

