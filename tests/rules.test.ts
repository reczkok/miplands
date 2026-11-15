import { describe, expect, it, vi } from 'vitest';
import * as blastsOf from '../src/blasts.ts';
import * as blocksOf from '../src/blocks.ts';
import { applied, compose, Mode, ruleOf } from '../src/bricks.ts';
import { Kind, SEA, STOREYS, VOLUME, woody } from '../src/cells.ts';
import * as creaturesOf from '../src/creatures.ts';
import * as playerOf from '../src/player.ts';

/** A field of soil under `floor` with `walls` on it and a sea up to `sea`, open to edits. */
function field(floor = 10, walls = (_x: number, _y: number, _z: number) => false, sea = 0) {
  const edits = new Map<string, number>();
  const get = (x: number, y: number, z: number) =>
    edits.get(`${x},${y},${z}`) ?? (y < floor || walls(x, y, z) ? Kind.soil : Kind.air);
  return {
    get,
    set: (x: number, y: number, z: number, kind: number) => void edits.set(`${x},${y},${z}`, kind),
    solid: (x: number, y: number, z: number) => get(x, y, z) !== Kind.air,
    wet: (x: number, y: number, z: number) =>
      y < sea && get(Math.floor(x), Math.floor(y), Math.floor(z)) === Kind.air,
  };
}

const seeded = (seed = 7) => () => (seed = (seed * 16807) % 2147483647) / 2147483647;

function standing(world: playerOf.World, x: number, y: number, z: number) {
  const player = playerOf.create(world);
  player.position.splice(0, 3, x, y, z);
  return player;
}

/** A player falling from `y` over `world` that opens its wings, looking level. */
function gliding(world: playerOf.World, y = 200) {
  const player = standing(world, 0.5, y, 0.5);
  player.face(0, 0);
  for (let n = 0; n < 4; n++) player.update(0.1);
  player.keys.add('Space');
  player.update(1 / 60);
  player.keys.delete('Space');
  expect(player.gliding).toBe(true);
  return player;
}

const speedOf = (player: playerOf.Player) => Math.hypot(...player.velocity);
const fly = (player: playerOf.Player, seconds: number) => {
  for (let n = 0; n < seconds * 60; n++) player.update(1 / 60);
};

describe('the wings', () => {
  it('gain speed in a dive and lose it in a climb', () => {
    const player = gliding(field());
    fly(player, 1);
    const level = speedOf(player);
    const high = player.position[1];

    player.face(0, -0.8);
    fly(player, 2);
    const dived = speedOf(player);
    expect(dived).toBeGreaterThan(level + 10);
    expect(player.position[1]).toBeLessThan(high - 20);

    const low = player.position[1];
    player.face(0, 0.6);
    fly(player, 1.5);
    expect(speedOf(player)).toBeLessThan(dived - 10);
    expect(player.position[1]).toBeGreaterThan(low + 5);
  });

  it('never climb higher than the speed can carry, and stall at the top', () => {
    const player = gliding(field());
    player.face(0, -1);
    fly(player, 3);
    const speed = speedOf(player);
    const from = player.position[1];
    player.face(0, 1.3);
    let top = from;
    for (let n = 0; n < 600; n++) {
      player.update(1 / 60);
      top = Math.max(top, player.position[1]);
    }
    // All the speed turned into height, less what the air took
    expect(top - from).toBeLessThan((speed * speed) / (2 * 20));
    expect(top - from).toBeGreaterThan(5);
    expect(speedOf(player)).toBeLessThan(playerOf.STALL * 3);
    expect(player.position[1]).toBeLessThan(top);
  });

  it('fold when they touch the ground', () => {
    const player = gliding(field(), 30);
    player.face(0, -0.5);
    fly(player, 6);
    expect(player.gliding).toBe(false);
    expect(player.position[1]).toBeCloseTo(10, 3);
  });

  it('rise on warm air', () => {
    const still = gliding(field());
    const warm = gliding({ ...field(), updraft: () => 15 });
    fly(still, 2);
    fly(warm, 2);
    expect(warm.position[1]).toBeGreaterThan(still.position[1] + 20);
  });

  it('lie flat, so they thread a gap one cell high', () => {
    // A wall across the way at z = -8, open only in the cell row y = 50; the eye at its middle
    const player = standing(field(10, (_x, y, z) => z === -8 && y !== 50), 0.5, 50.5 - 1.6, 0.5);
    player.face(0, 0);
    player.openWings([0, 0, -24]);
    fly(player, 0.6);
    expect(player.gliding).toBe(true);
    expect(player.position[2]).toBeLessThan(-9);
    expect(player.overlaps(0, 50, -8)).toBe(false);
  });

  it('fold under a low roof without rising into it, and stand once out from under it', () => {
    // A roof a cell over the ground for x below 6, skimmed under from its open edge
    const world = field(10, (x, y) => y === 11 && x < 6);
    const player = standing(world, 6, 10.5 - 1.6, 0.5);
    player.face(Math.PI / 2, 0);
    player.openWings([-6, 0, 0]);
    let highest = 0;
    for (let n = 0; n < 90 && player.gliding; n++) {
      player.update(1 / 60);
      highest = Math.max(highest, player.position[1] + 0.6);
    }
    expect(player.position[0]).toBeLessThan(5.6);
    expect(player.gliding).toBe(false);
    expect(player.position[1]).toBeCloseTo(10, 3);
    expect(highest).toBeLessThanOrEqual(11);
    expect(player.eye[1]).toBeLessThan(11);
    player.face(-Math.PI / 2, 0);
    player.keys.add('KeyW');
    for (let n = 0; n < 40; n++) player.update(0.05);
    expect(player.position[0]).toBeGreaterThan(6.5);
    expect(player.eye[1]).toBeCloseTo(11.6, 1);
  });

  it('surge on a caught wisp, and the surge fades', () => {
    const still = gliding(field());
    const boosted = gliding(field());
    fly(still, 0.5);
    fly(boosted, 0.5);
    boosted.boost();
    fly(still, 1);
    fly(boosted, 1);
    const gained = speedOf(boosted) - speedOf(still);
    expect(gained).toBeGreaterThan(25);
    // The push dies within a couple of seconds; the air then takes the speed it gave
    fly(still, 6);
    fly(boosted, 6);
    expect(boosted.surge).toBeLessThan(0.01);
    expect(speedOf(boosted) - speedOf(still)).toBeLessThan(gained * 0.6);
  });
});

describe('the player', () => {
  it('turns right with the mouse, looks up with it and walks where it looks', () => {
    const player = standing(field(), 0.5, 10, 0.5);
    expect(playerOf.facing(0, 0)[2]).toBe(-1);

    player.turn(300, 0);
    expect(playerOf.facing(player.yaw, player.pitch)[0]).toBeGreaterThan(0.5); // +x is right of -z
    player.turn(0, -200);
    expect(playerOf.facing(player.yaw, player.pitch)[1]).toBeGreaterThan(0.3);

    player.keys.add('KeyW');
    for (let n = 0; n < 10; n++) player.update(0.1);
    const [x, , z] = playerOf.facing(player.yaw, 0);
    const walked = [player.position[0] - 0.5, player.position[2] - 0.5];
    expect(walked[0]! * x + walked[1]! * z).toBeCloseTo(4.5, 1);
    expect(walked[0]! * z - walked[1]! * x).toBeCloseTo(0, 5);
  });

  it('stops at a wall and slides along it', () => {
    const player = standing(field(10, (x) => x >= 5), 2.5, 10, 0.5);
    player.face(-Math.PI / 4, 0); // towards +x and -z
    player.keys.add('KeyW');
    for (let n = 0; n < 20; n++) player.update(0.1);
    expect(player.position[0]).toBeCloseTo(5 - 0.28, 2);
    expect(player.position[2]).toBeLessThan(-5);
    expect(player.position[1]).toBe(10);
  });

  it('lands on the ground, and jumps from it', () => {
    const player = standing(field(), 0.5, 14, 0.5);
    for (let n = 0; n < 20; n++) player.update(0.1);
    expect(player.position[1]).toBeCloseTo(10, 3);

    player.keys.add('Space');
    player.update(0.1);
    player.keys.clear();
    player.update(0.1);
    expect(player.position[1]).toBeGreaterThan(10.8);
    for (let n = 0; n < 20; n++) player.update(0.1);
    expect(player.position[1]).toBeCloseTo(10, 3);
  });

  it('sprints and jumps higher on a caught wisp, for a moment', () => {
    const walked = (boost: boolean) => {
      const player = standing(field(), 0.5, 10, 0.5);
      player.update(0.1);
      if (boost) player.boost();
      player.keys.add('KeyW');
      player.update(0.25);
      const ran = -(player.position[2] - 0.5);
      player.keys.clear();
      player.keys.add('Space');
      player.update(1 / 60);
      player.keys.clear();
      let top = 0;
      for (let n = 0; n < 60; n++) {
        player.update(1 / 60);
        top = Math.max(top, player.position[1]);
      }
      return { ran, top, surge: player.surge };
    };
    const plain = walked(false);
    const boosted = walked(true);
    expect(boosted.ran).toBeGreaterThan(plain.ran * 1.5);
    expect(boosted.top).toBeGreaterThan(plain.top + 0.4);
    expect(boosted.surge).toBeLessThan(0.3);
  });

  it('sinks slowly in water, rises with Space and swims slower than it walks', () => {
    const player = standing(field(2, undefined, 8), 0.5, 5, 0.5);
    for (let n = 0; n < 10; n++) player.update(0.1);
    expect(player.position[1]).toBeGreaterThan(3.7);
    expect(player.position[1]).toBeLessThan(5);

    player.keys.add('Space').add('KeyW');
    for (let n = 0; n < 10; n++) player.update(0.1);
    expect(player.position[1]).toBeGreaterThan(5.5);
    expect(0.5 - player.position[2]).toBeCloseTo(2, 1); // a second at 2 cells a second
    for (let n = 0; n < 30; n++) player.update(0.1);
    expect(player.position[1]).toBeGreaterThan(6.9); // it keeps its head up at the surface
    expect(player.position[1]).toBeLessThan(8);
  });

  it('aims at the cell it looks at, and the side it sees', () => {
    const player = standing(field(), 0.5, 10, 0.5);
    player.face(0, -1.2);
    player.update(0);
    expect(player.aim).toMatchObject({ found: true, y: 9, ny: 1 });
    player.face(0, 0.5);
    player.update(0);
    expect(player.aim.found).toBe(false);
  });
});

describe('the blocks', () => {
  it('keep an edit when the land around it is generated again, and flood a pit', () => {
    const land = () => {
      const voxels = new Uint8Array(VOLUME * VOLUME * STOREYS);
      return voxels.fill(Kind.soil, 0, VOLUME * VOLUME * (SEA + 4));
    };
    const blocks = blocksOf.create();
    expect(blocks.ready).toBe(false);
    blocks.adopt(land(), 0, 0, 0);
    expect(blocks.ground(70, 70)).toBe(SEA + 4);
    for (let y = SEA + 3; y >= SEA - 2; y--) blocks.set(70, y, 70, Kind.air);
    expect(blocks.wet(70.5, SEA - 1.5, 70.5)).toBe(true);
    expect(blocks.wet(70.5, SEA + 1, 70.5)).toBe(false);

    blocks.adopt(land(), 32, 0, -32);
    expect(blocks.ground(70, 70)).toBe(SEA - 2);
    expect(blocks.ground(71, 70)).toBe(SEA + 4);

    const words = new Uint32Array(64);
    expect(blocks.voxelEdits([32, 0, -32], words)).toBe(6);
  });
});

describe('a rule', () => {
  /** What a shape of `kind` laid as `mode` makes of a cell that held `was`. */
  const press = (was: number, kind: number, mode: number) =>
    (mode === Mode.coat && (was === Kind.air || woody(was))) || (mode === Mode.fill && was !== Kind.air) ? was : kind;

  it('laid over a rule does what the two shapes do one after the other', () => {
    const kinds = Object.values(Kind);
    const modes = [Mode.all, Mode.coat, Mode.fill];
    let wrong = 0;
    for (const first of kinds) {
      for (const then of kinds) {
        for (const a of modes) {
          for (const b of modes) {
            const rule = compose(ruleOf(first, a), ruleOf(then, b));
            for (const was of kinds) if (applied(rule, was) !== press(press(was, first, a), then, b)) wrong++;
          }
        }
      }
    }
    expect(wrong).toBe(0);
  });

  it('keeps one rule a cell where a place is carved, heaped, coated and carved again, as the edits in order leave it', () => {
    // Soil with a tree's trunk and crown through the place
    const land = () => {
      const cells = new Uint8Array(VOLUME * VOLUME * STOREYS).fill(Kind.soil, 0, VOLUME * VOLUME * (SEA + 4));
      for (let y = SEA + 4; y < SEA + 14; y++) cells[66 + VOLUME * (64 + VOLUME * y)] = y < SEA + 10 ? Kind.wood : Kind.leaf;
      return cells;
    };
    const at = [64.5, SEA + 4, 64.5];
    const [heap] = [blastsOf.mound([64.5, SEA + 2.5, 64.5], 5, Kind.sand)];
    const edits = [...shaped(blastsOf.crater(at, 6, 1)), heap!, { ...heap!, kind: Kind.ash, mode: Mode.coat }, ...shaped(blastsOf.crater(at, 4, 2))];
    // The four edits pressed into the land in order, a cell at a time
    const pressed = land();
    for (const shape of edits) {
      blocksOf.eachMarked(shape, (x, y, z) => {
        const cell = x + VOLUME * (z + VOLUME * y);
        pressed[cell] = press(pressed[cell]!, shape.kind, shape.mode);
      });
    }
    const blocks = blocksOf.create();
    blocks.adopt(land(), 0, 0, 0);
    blocks.stamp(edits);
    blocks.work();
    const bytes = blocks.bricks.sizes().bytes;
    const differing = () => {
      let count = 0;
      for (let y = 0; y < STOREYS; y++) for (let z = 0; z < VOLUME; z++) for (let x = 0; x < VOLUME; x++) if (blocks.get(x, y, z) !== pressed[x + VOLUME * (z + VOLUME * y)]) count++;
      return count;
    };
    expect(differing()).toBe(0);
    // Away and back, the volume is laid anew from the bricks alone
    blocks.adopt(land(), 1024, 0, 0);
    blocks.adopt(land(), 0, 0, 0);
    expect(differing()).toBe(0);
    // The same four again and again leave no more behind than once did
    for (let n = 0; n < 9; n++) blocks.stamp(edits);
    blocks.work();
    expect(blocks.bricks.sizes().bytes).toBeLessThanOrEqual(bytes);
  });
});

/** A shape's steps run to their end. */
function shaped(steps: Generator<void, blocksOf.Shape[]>) {
  for (;;) {
    const step = steps.next();
    if (step.done) return step.value;
  }
}

describe('a blast', () => {
  const land = () => new Uint8Array(VOLUME * VOLUME * STOREYS).fill(Kind.soil, 0, VOLUME * VOLUME * (SEA + 4));

  it('leaves room for two hundred big craters in a session, the last carved as deep as the first', () => {
    const blocks = blocksOf.create(() => SEA + 4);
    const big = shaped(blastsOf.crater([0.5, SEA + 4, 0.5], 48, 1, blastsOf.HEAVY));
    // On a grid 110 cells apart, ten to a row
    const centre = (n: number) => [(n % 10) * 110, Math.floor(n / 10) * 110] as const;
    let landed = 0;
    for (let n = 0; n < 200; n++) {
      const [x, z] = centre(n);
      blocks.stamp(
        big.map((shape) => ({ ...shape, min: [shape.min[0] + x, shape.min[1], shape.min[2] + z] as const })),
        () => landed++,
      );
    }
    blocks.work();
    expect(landed).toBe(200);
    const depths = [0, 199].map((n) => {
      const [x, z] = centre(n);
      blocks.adopt(land(), x - 64, 0, z - 64);
      return blocks.ground(x, z);
    });
    expect(depths[0]).toBeLessThan(SEA - 10);
    expect(depths[1]).toBe(depths[0]);
  }, 60_000);

  it('carves a crater lined with scorched rock, which an edit after it builds in and a refill keeps', () => {
    const blocks = blocksOf.create();
    blocks.adopt(land(), 0, 0, 0);
    blocks.set(64, SEA + 3, 64, Kind.stone);
    const at = [64.5, SEA + 4, 64.5];
    const stamped = vi.fn();
    blocks.stamp(blastsOf.crater(at, 6, 1), stamped);
    blocks.work();
    expect(stamped).toHaveBeenCalled();
    // The bowl: open at the burst, deeper than a few cells, and far less so out at its rim
    expect(blocks.get(64, SEA + 3, 64)).toBe(Kind.air);
    expect(blocks.ground(64, 64)).toBeLessThan(SEA + 2);
    expect(blocks.ground(64 + 12, 64)).toBe(SEA + 4);
    expect(blocks.get(64, blocks.ground(64, 64) - 1, 64)).toBe(Kind.ash);
    blocks.set(64, blocks.ground(64, 64), 64, Kind.lamp);

    const floor = blocks.ground(64, 64);
    blocks.adopt(land(), 0, 0, 0);
    expect(blocks.get(64, SEA + 3, 64)).toBe(Kind.air);
    expect(blocks.get(64, floor - 1, 64)).toBe(Kind.lamp);
    expect(blocks.get(64, floor - 2, 64)).toBe(Kind.ash);
  });

  it('heaps a mound into the air alone, and keeps a later dig through it', () => {
    const blocks = blocksOf.create();
    blocks.adopt(land(), 0, 0, 0);
    blocks.stamp([blastsOf.mound([64.5, SEA + 4.5, 64.5], 3, Kind.sand)]);
    blocks.work();
    expect(blocks.ground(64, 64)).toBeGreaterThan(SEA + 5);
    expect(blocks.get(64, SEA + 3, 64)).toBe(Kind.soil);
    blocks.set(64, SEA + 4, 64, Kind.air);
    blocks.adopt(land(), 0, 0, 0);
    expect(blocks.get(64, SEA + 4, 64)).toBe(Kind.air);
    expect(blocks.get(64, SEA + 5, 64)).toBe(Kind.sand);
  });
});

describe('a Cinderknoll', () => {
  function night(far = 6.5) {
    const world = field();
    world.set(3, 9, 0, Kind.stone);
    const prey = { position: [0.5, 10, 0.5], shove: vi.fn() };
    const flare = vi.fn();
    const knolls = creaturesOf.create(world, prey, 1, flare, seeded());
    Object.assign(knolls.actors[0]!, { x: far, y: 10, z: 0.5 });
    const { Knoll, runner } = knolls;
    /** Steps until the actor is in `state`, and returns the states it went through. */
    const until = (state: number, seconds = 12) => {
      const seen = [runner.state(0)];
      for (let n = 0; n < seconds * 60 && runner.state(0) !== state; n++) {
        knolls.update(1 / 60);
        if (runner.state(0) !== seen.at(-1)) seen.push(runner.state(0));
      }
      return seen;
    };
    return { world, prey, flare, knolls, Knoll, runner, until };
  }

  it('waddles over the ground a little each frame, never jumping', () => {
    const { knolls, Knoll, runner } = night(12.5);
    knolls.daylight(true);
    const actor = knolls.actors[0]!;
    let [x, y, z] = [actor.x, actor.y, actor.z];
    let most = 0;
    let walked = 0;
    for (let n = 0; n < 600 && runner.state(0) !== Knoll.fuse; n++) {
      knolls.update(1 / 60);
      most = Math.max(most, Math.hypot(actor.x - x, actor.y - y, actor.z - z));
      walked += Math.hypot(actor.x - x, actor.z - z);
      [x, y, z] = [actor.x, actor.y, actor.z];
    }
    expect(walked).toBeGreaterThan(4);
    expect(most).toBeLessThan(0.08);
  });

  it('rests by day, stalks the player at dusk and bursts beside them', () => {
    const { prey, flare, knolls, Knoll, runner, until } = night();
    for (let n = 0; n < 120; n++) knolls.update(1 / 60);
    expect(runner.state(0)).toBe(Knoll.rest);

    knolls.daylight(true);
    const seen = until(Knoll.gone);
    expect(seen.slice(0, 5)).toEqual([Knoll.rest, Knoll.wake, Knoll.idle, Knoll.notice, Knoll.stalk]);
    expect(seen.slice(-3)).toEqual([Knoll.fuse, Knoll.burst, Knoll.gone]);
    expect(knolls.bursts).toBe(1);
    expect(flare).toHaveBeenCalledWith(expect.any(Number), 10.4, expect.closeTo(0.5), true);

    expect(Math.abs(knolls.actors[0]!.x - 0.5)).toBeLessThan(2.5);
    expect(prey.shove.mock.calls[0]![0]).toBeCloseTo(-9);
    expect(knolls.shown(0)).toBe(false);
  });

  it('calms down when the player backs away from its fuse', () => {
    const { prey, knolls, Knoll, runner, until } = night();
    knolls.daylight(true);
    until(Knoll.fuse);
    expect(runner.state(0)).toBe(Knoll.fuse);
    for (let n = 0; n < 6; n++) knolls.update(1 / 60);
    expect(knolls.glow(0)).toBeGreaterThan(1);

    prey.position[0] = -6;
    for (let n = 0; n < 150; n++) knolls.update(1 / 60);
    expect(knolls.bursts).toBe(0);
    expect(runner.state(0)).not.toBe(Knoll.fuse);
  });

  it('pops under two hits, harming nothing, and comes back far away', () => {
    const { world, prey, flare, knolls, Knoll, runner, until } = night(2.5);
    expect(knolls.aimed([0.5, 10.4, 0.5], [1, 0, 0], 5)).toBe(0);
    knolls.hit(0);
    knolls.update(1 / 60);
    expect(runner.state(0)).toBe(Knoll.stunned);
    knolls.hit(0);
    knolls.update(1 / 60);
    expect(runner.state(0)).toBe(Knoll.popped);
    expect(knolls.aimed([0.5, 10.4, 0.5], [1, 0, 0], 8)).toBe(-1);
    until(Knoll.gone);
    expect(flare).toHaveBeenCalledWith(expect.any(Number), 10.4, 0.5, false);
    expect(knolls.aimed([0.5, 10.4, 0.5], [1, 0, 0], 8)).toBe(-1);
    expect(world.get(4, 9, 0)).toBe(Kind.soil);
    expect(prey.shove).not.toHaveBeenCalled();

    until(Knoll.rest);
    const { x, z } = knolls.actors[0]!;
    expect(Math.hypot(x - 0.5, z - 0.5)).toBeGreaterThan(11);
    expect(knolls.shown(0)).toBe(true);
  });
});
