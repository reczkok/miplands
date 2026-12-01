import { expect, it } from 'vitest';
import { Kind } from '../src/cells.ts';
import { BENCH } from '../src/recipes.ts';
import { landed } from './shoot.ts';

/** The cells of `kinds` in a recipe tree's box over the ground its foot stands on, and the grove wood within its cleared reach. */
const count = (shot: Awaited<ReturnType<typeof landed>>, id: number, kinds: readonly number[]) => {
  const { blocks, terrain } = shot.loam;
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
  const { player, blocks } = shot.loam;
  player.position.splice(0, 3, x, 120, z);
  for (let n = 0; n < 600 && !(blocks.ready && blocks.holds(x, z) && blocks.ground(x, z) > 0); n++) await shot.run(1);
  await shot.run(20);
};

it('grows every bench tree on the ground at its foot', async () => {
  const shot = await landed(320, 180, { treeBench: true });
  shot.loam.player.toggleFlying();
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
  shot.loam.player.toggleFlying();
  const oak = 0;
  const [x, z] = BENCH[oak]!.at;
  await standAt(shot, x, z);
  const before = count(shot, oak, [Kind.oakBark]);
  expect(before.own).toBeGreaterThan(30);
  expect(before.grove).toBe(0);
  // Blocks laid and dug in a ring round the foot
  const { blocks } = shot.loam;
  for (let n = 0; n < 12; n++) {
    const [cx, cz] = [x + Math.round(Math.cos(n) * (5 + (n % 4))), z + Math.round(Math.sin(n) * (5 + (n % 4)))];
    const ground = blocks.ground(cx, cz);
    shot.loam.put(cx, ground, cz, n % 2 ? Kind.stone : Kind.air);
    if (n % 2 === 0) shot.loam.put(cx, ground - 1, cz, Kind.air);
  }
  await shot.run(30);
  expect(count(shot, oak, [Kind.oakBark])).toEqual(before);
  // Away until the volume lets the bench go, and back until it fills it again
  await standAt(shot, x + 600, z);
  await standAt(shot, x, z);
  expect(count(shot, oak, [Kind.oakBark])).toEqual(before);
  shot.destroy();
}, 240_000);

it('burns a recipe tree whole where lava reaches its foot', async () => {
  const shot = await landed(320, 180, { treeBench: true });
  shot.loam.player.toggleFlying();
  const giant = BENCH.findIndex((tree) => tree.species === 'giant');
  const [x, z] = BENCH[giant]!.at;
  await standAt(shot, x, z + 20);
  expect(count(shot, giant, [Kind.giantBark]).own).toBeGreaterThan(200);
  // The middle of its umbrella, high over the smaller trees round it and out of its neighbours' reach
  const { blocks } = shot.loam;
  const foot = blocks.ground(x, z);
  const umbrella = () => {
    let leaves = 0;
    for (let cz = z - 6; cz <= z + 6; cz++) for (let cx = x - 6; cx <= x + 6; cx++) for (let y = foot + 20; y < foot + 48; y++) if (blocks.get(cx, y, cz) === Kind.leaf) leaves++;
    return leaves;
  };
  expect(umbrella()).toBeGreaterThan(100);
  shot.loam.fluid.pour(x + 3.5, z + 3.5, { lava: 3, reach: 1.5, seconds: 4 });
  for (let n = 0; n < 60 * 12 && count(shot, giant, [Kind.giantBark]).own > 0; n += 30) await shot.run(30);
  expect(count(shot, giant, [Kind.giantBark]).own).toBe(0);
  expect(umbrella()).toBe(0);
  shot.destroy();
}, 240_000);

it('burns a world giant whole where lava reaches its foot, from every ring', async () => {
  const shot = await landed(320, 180);
  shot.loam.player.toggleFlying();
  // A grown giant of the lake district north-east of the spawn
  const [x, z] = [2843, 3037];
  await standAt(shot, x, z + 20);
  const { blocks } = shot.loam;
  // Its bole, three cells wide and well clear of the smaller giants round it
  const bark = () => {
    let cells = 0;
    const foot = blocks.ground(x, z);
    for (let cz = z - 2; cz <= z + 2; cz++) for (let cx = x - 2; cx <= x + 2; cx++) for (let y = foot; y < foot + 30; y++) if (blocks.get(cx, y, cz) === Kind.giantBark) cells++;
    return cells;
  };
  expect(bark()).toBeGreaterThan(60);
  shot.loam.fluid.pour(x + 3.5, z + 3.5, { lava: 3, reach: 1.5, seconds: 4 });
  const crown = () => {
    let cells = 0;
    const foot = blocks.ground(x, z);
    for (let cz = z - 8; cz <= z + 8; cz++) for (let cx = x - 8; cx <= x + 8; cx++) for (let y = foot + 26; y < foot + 46; y++) if (blocks.get(cx, y, cz) === Kind.leaf) cells++;
    return cells;
  };
  expect(crown()).toBeGreaterThan(300);
  for (let n = 0; n < 60 * 12 && bark() > 0; n += 30) await shot.run(30);
  expect(bark()).toBe(0);
  expect(crown()).toBe(0);
  // It stays felled for the session, however many trees burn after it
  for (let n = 0; n < 400; n++) shot.loam.terrain.fell(2000 + (n % 20) * 8, 2000 + Math.floor(n / 20) * 8);
  shot.loam.terrain.regenerate(x, z);
  shot.loam.blocks.renew();
  await shot.run(4);
  expect(bark()).toBe(0);
  expect(crown()).toBe(0);
  shot.destroy();
}, 240_000);
