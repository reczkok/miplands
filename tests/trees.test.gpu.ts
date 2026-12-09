import { d, std, tgpu } from 'typegpu';
import { expect, it } from 'vitest';
import { Kind, leafy, woody } from '../src/world/cells.ts';
import type { Command } from '../src/app/scene.ts';
import type { Plan } from '../src/effects/felling.ts';
import type { LandTree } from '../src/world/trees.ts';
import { landed } from './shoot.ts';

type Place = readonly [number, number, number];

/** A scene on the land, a spot beside the player, and how to wait out its edits. */
async function land() {
  const shot = await landed(160, 90);
  const { scene } = shot;
  const { blocks, player } = scene;
  player.update = () => {};
  const settle = async (frames: number) => {
    await shot.run(1);
    for (let n = 0; n < 900 && blocks.working; n++) await shot.run(1);
    await shot.run(frames);
  };
  const count = (cells: readonly Place[], kind: number) => cells.filter(([cx, cy, cz]) => blocks.get(cx, cy, cz) === kind).length;
  const plans: Plan[] = [];
  const fell = scene.timber.fell;
  scene.timber.fell = (plan, felling) => (plans.push(plan), fell(plan, felling));
  /**
   * Runs frames until a felled tree topples, and tells how many of its cells `left()` counted the
   * frame before and on that frame, and how many frames the felled tree and its chunks stayed
   * after; and where its hinge started, went lowest and lay last, over the ground under its trunk
   */
  const toppling = async (left: () => number) => {
    let before = left();
    for (let n = 0; n < 900 && !scene.timber.falling; n++) {
      before = left();
      await shot.run(1);
    }
    const [plan] = plans;
    const at = { before, after: left(), active: scene.timber.active, frames: 0, pivot: plan?.pivot, lowest: Infinity, lay: 0, ground: 0 };
    for (; at.frames < 1200 && scene.timber.active; at.frames++) {
      const [hinge] = scene.timber.hinges;
      if (hinge && plan) {
        at.lowest = Math.min(at.lowest, hinge[1]);
        at.lay = hinge[1];
        const [hx, hz] = [hinge[0] - plan.pivot[0] + plan.hinge[0], hinge[2] - plan.pivot[2] + plan.hinge[2]];
        at.ground = blocks.ground(Math.floor(hx), Math.floor(hz));
      }
      await shot.run(1);
    }
    return at;
  };
  return {
    shot,
    scene,
    blocks,
    settle,
    count,
    toppling,
    x: Math.floor(player.position[0]!) + 12,
    z: Math.floor(player.position[2]!),
  };
}

/** A land oak by the spawn, its bark's foot at `OAK`, and a grove's birch further off. */
const [OAK, BIRCH] = [
  [3828, 41, -2764],
  [3849, 43, -2716],
] as const;

/** A land oak's wood and leaves from `rise` cells over its foot up. */
function oakOf(blocks: { get(x: number, y: number, z: number): number }, [x, y, z]: Place, rise = -2) {
  let count = 0;
  for (let dy = rise; dy < 24; dy++)
    for (let dz = -5; dz <= 5; dz++) for (let dx = -5; dx <= 5; dx++) if (woody(blocks.get(x + dx, y + dy, z + dz))) count++;
  return count;
}

/**
 * A land oak goes whole once a dig or a charge takes the ground from under its trunk's foot: its
 * cells leave the volume in one frame, on which it starts toppling as one body that lies a moment
 * and breaks up, and it is felled for good: its square reads felled and the rings' word for it is
 * 0. An oak further off stays.
 */
it.each(['dig', 'charge'] as const)(
  'takes away a land oak whose foot a %s takes',
  async (how) => {
    const { shot, scene, blocks, settle, toppling } = await land();
    const [x, y, z] = OAK;
    const [whole, kept] = [oakOf(blocks, OAK), oakOf(blocks, BIRCH)];
    expect([blocks.get(x, y, z), whole > 200, kept > 50, scene.timber.active]).toEqual([Kind.oakBark, true, true, false]);
    const command: Command = how === 'dig' ? { command: 'dig', cell: [x, y - 1, z] } : { command: 'set', cell: [x + 2, y, z] };
    expect(scene.apply(command)).toBe(true);
    // A charge's fuse burns a few seconds first, and its crater takes some of the tree's cells
    const fell = await toppling(() => oakOf(blocks, OAK));
    expect([fell.before > (how === 'dig' ? whole - 2 : 50), fell.after, fell.active, fell.frames > 150, fell.frames < 1200]).toEqual([
      true,
      0,
      true,
      true,
      true,
    ]);
    // Its hinge drops onto the ground under its trunk rather than hanging where its foot was
    expect([fell.pivot !== undefined, Math.abs(fell.lay - fell.ground) < 0.1]).toEqual([true, true]);
    expect(scene.timber.active).toBe(false);
    await settle(30);
    expect([oakOf(blocks, OAK), oakOf(blocks, BIRCH)]).toEqual([0, kept]);
    const asked = scene.trees.ask([[Math.floor(x / 8), Math.floor(z / 8)]]);
    await shot.run(6);
    expect([scene.terrain.recipes.felled(x, z), (await asked)[0]!.word]).toEqual([true, 0]);
    shot.destroy();
  },
  120_000,
);

/** A cut through a land oak's trunk topples the trunk over the cut and the whole crown, breaking up; the stump stays, felled or not. */
it("takes a land oak's crown and the trunk over a cut through it", async () => {
  const { shot, scene, blocks, settle, toppling } = await land();
  const [x, y, z] = OAK;
  const whole = oakOf(blocks, OAK, 3);
  expect(scene.apply({ command: 'dig', cell: [x, y + 2, z] })).toBe(true);
  const fell = await toppling(() => oakOf(blocks, OAK, 3));
  expect([fell.before, fell.after, fell.active, fell.frames > 150, fell.frames < 1200]).toEqual([whole, 0, true, true, true]);
  // It turns on its stump's top, never dropping through it
  expect([fell.pivot?.[1], fell.lowest, fell.ground]).toEqual([y + 2, y + 2, y + 2]);
  await settle(30);
  expect([oakOf(blocks, OAK, 2), blocks.get(x, y, z), blocks.get(x, y + 1, z), scene.timber.active]).toEqual([
    0,
    Kind.oakBark,
    Kind.oakBark,
    false,
  ]);
  shot.destroy();
}, 120_000);

/** A grove's birch cut through its trunk topples over the cut too, its stump left. */
it("takes a land birch's crown and the trunk over a cut through it", async () => {
  const { shot, scene, blocks, settle, toppling } = await land();
  const [x, y, z] = BIRCH;
  const whole = oakOf(blocks, BIRCH, 3);
  expect([blocks.get(x, y, z), whole > 50]).toEqual([Kind.bark, true]);
  expect(scene.apply({ command: 'dig', cell: [x, y + 2, z] })).toBe(true);
  const fell = await toppling(() => oakOf(blocks, BIRCH, 3));
  expect([fell.before, fell.after, fell.active, fell.frames > 150, fell.frames < 1200]).toEqual([whole, 0, true, true, true]);
  expect([fell.pivot?.[1], fell.lowest, fell.ground]).toEqual([y + 2, y + 2, y + 2]);
  expect(scene.timber.active).toBe(false);
  await settle(30);
  expect([oakOf(blocks, BIRCH, 2), blocks.get(x, y, z), blocks.get(x, y + 1, z)]).toEqual([0, Kind.bark, Kind.bark]);
  shot.destroy();
}, 120_000);

/** Wood set into a land oak's trunk holds it up, as its bark did. */
it('keeps a land oak whose bark is set to wood', async () => {
  const { shot, scene, blocks, settle } = await land();
  const [x, y, z] = OAK;
  const whole = oakOf(blocks, OAK);
  scene.put(x, y + 2, z, Kind.wood);
  await settle(30);
  await settle(30);
  expect([oakOf(blocks, OAK), blocks.get(x, y + 2, z), scene.timber.active]).toEqual([whole, Kind.wood, false]);
  shot.destroy();
}, 120_000);

it('keeps placed wood held only from the side when a dig beside it leaves it in the air', async () => {
  const { shot, scene, blocks, settle, count, x, z } = await land();
  const foot = blocks.ground(x, z);
  // A stone pillar six high, a beam of wood six long out from its top, a stone on the beam
  const pillar = Array.from({ length: 6 }, (_, dy) => [x, foot + dy, z] as const);
  const beam = Array.from({ length: 6 }, (_, dx) => [x + 1 + dx, foot + 5, z] as const);
  const stone = [x + 4, foot + 6, z] as const;
  for (const [cx, cy, cz] of [...pillar, stone]) scene.put(cx, cy, cz, Kind.stone);
  for (const [cx, cy, cz] of beam) scene.put(cx, cy, cz, Kind.wood);
  await settle(5);
  expect([count(pillar, Kind.stone), count(beam, Kind.wood), blocks.get(...stone)]).toEqual([6, 6, Kind.stone]);
  expect(scene.apply({ command: 'dig', cell: [...stone] })).toBe(true);
  await settle(30);
  await settle(30);
  expect([blocks.get(...stone), count(beam, Kind.wood)]).toEqual([Kind.air, 6]);
  shot.destroy();
}, 120_000);

/** One leaf dug from a land oak's crown takes nothing else while its trunk stands. */
it("keeps a land oak's crown when one of its leaves is dug", async () => {
  const { shot, scene, blocks, settle } = await land();
  const [x, y, z] = OAK;
  const leaves = () => {
    let count = 0;
    for (let dy = 5; dy < 24; dy++)
      for (let dz = -5; dz <= 5; dz++) for (let dx = -5; dx <= 5; dx++) if (blocks.get(x + dx, y + dy, z + dz) === Kind.leaf) count++;
    return count;
  };
  const crown = leaves();
  expect([blocks.get(x - 3, y + 7, z), crown > 200]).toEqual([Kind.leaf, true]);
  expect(scene.apply({ command: 'dig', cell: [x - 3, y + 7, z] })).toBe(true);
  await settle(30);
  await settle(30);
  expect(leaves()).toBe(crown - 1);
  shot.destroy();
}, 120_000);

/** The CPU's twin of a land oak's stamp gives each cell the GPU's own stamp code gives, a dented leaf aside. */
it('stamps a land oak on the CPU as the GPU does', async () => {
  const { shot, scene } = await land();
  const [x, , z] = OAK;
  const square = [Math.floor(x / 8), Math.floor(z / 8)] as const;
  const asked = scene.trees.ask([square]);
  await shot.run(6);
  const [found] = await asked;
  const [tree] = (await scene.trees.grow([found!], scene.blocks.get)) as [LandTree];
  const [low, high] = [tree.low, tree.high];
  const [across, up, along] = [Math.ceil((high[0] - low[0]) / 4), high[1] - low[1], high[2] - low[2]];
  const ONE = tgpu.const(d.vec4i, d.vec4i(found!.trunk[0], tree.foot[1], found!.trunk[1], found!.word | 0));
  const AT = tgpu.const(d.vec2i, d.vec2i(...square));
  const LOW = tgpu.const(d.vec3i, d.vec3i(...low));
  const kindsAt = scene.terrain.recipes.kindsAtWith((at) => {
    'use gpu';
    return std.select(d.vec4i(), d.vec4i(ONE.$), std.all(std.eq(at, AT.$)));
  });
  const kinds = shot.root.createBuffer(d.arrayOf(d.vec4u, across * up * along)).$usage('storage');
  const out = kinds.as('mutable');
  shot.root
    .createComputePipeline({
      compute: tgpu.computeFn({ workgroupSize: [64], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
        'use gpu';
        if (id.x >= across * up * along) return;
        const cell =
          LOW.$ + d.vec3i(d.i32(id.x % across) * 4, d.i32(std.intdiv(id.x, across * along)), d.i32(std.intdiv(id.x, across) % along));
        out.$[id.x] = kindsAt(cell);
      }),
    })
    .dispatchWorkgroups(Math.ceil((across * up * along) / 64));
  const gpu = await kinds.read();
  const mismatches: string[] = [];
  let [cells, dents] = [0, 0];
  for (let n = 0; n < gpu.length; n++) {
    for (let k = 0; k < 4; k++) {
      const cell = [
        low[0] + (n % across) * 4 + k,
        low[1] + Math.floor(n / (across * along)),
        low[2] + (Math.floor(n / across) % along),
      ] as const;
      const [g, c] = [gpu[n]![k]!, tree.kindAt(...cell)];
      if (c !== 0) cells++;
      if (g === 0 && leafy(c)) dents++;
      else if (g !== c) mismatches.push(`${cell}: gpu ${g} cpu ${c}`);
    }
  }
  expect([mismatches, cells > 200, dents < cells / 4]).toEqual([[], true, true]);
  kinds.destroy();
  shot.destroy();
}, 120_000);
