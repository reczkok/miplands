import { describe, expect, it } from 'vitest';
import { DRAFT } from '../src/world/cells.ts';
import * as playerOf from '../src/sim/player.ts';

function run(player: playerOf.Player, seconds: number) {
  for (let n = 0; n < seconds * 60; n++) player.update(1 / 60);
}

/** A body on a floor at 10, facing -z, with a wall across z -20. */
function walker() {
  const player = playerOf.create({ solid: (_x, y, z) => y < 10 || z < -20, water: () => null });
  player.position.splice(0, 3, 0.5, 10, 0.5);
  return player;
}

/** A body floating at the surface of a wide pool, floor at 10 and surface `DRAFT` under 20, whose water runs at `current`. */
function floater(current?: readonly [number, number, number]) {
  const player = playerOf.create({
    solid: (_x, y) => y < 10,
    water: (_x, y) => (y >= 10 && y < 20 - DRAFT ? 20 - DRAFT : null),
    current: () => current,
  });
  player.position.splice(0, 3, 0.5, 15, 0.5);
  player.keys.add('Space');
  run(player, 4);
  player.keys.delete('Space');
  run(player, 1);
  return player;
}

describe('sprinting', () => {
  const starts: Record<string, (player: playerOf.Player) => void> = {
    'W tapped twice': (player) => {
      player.keys.add('KeyW');
      player.update(1 / 60);
      player.keys.delete('KeyW');
      player.update(1 / 60);
      player.keys.add('KeyW');
    },
    'Shift held': (player) => player.keys.add('KeyW').add('ShiftLeft'),
    'the stick at its rim': (player) => player.stick.splice(0, 2, 0, 1),
  };
  it.each(Object.keys(starts))('runs 2.2 times a walk from %s, until it meets a wall', (start) => {
    const player = walker();
    starts[start]!(player);
    const from = player.position[2];
    run(player, 1);
    expect(player.sprinting).toBe(true);
    expect(from - player.position[2]).toBeCloseTo(4.5 * 2.2, 0);
    run(player, 2);
    expect(player.position[2]).toBeGreaterThan(-20);
    expect(player.sprinting).toBe(false);
  });

  it('swims 4 times as fast along the view: afloat at the surface looking a little down, deeper to dive', () => {
    const player = floater();
    player.face(Math.PI / 2, -0.2);
    player.keys.add('KeyW').add('ShiftLeft');
    const [x, y] = player.position;
    run(player, 1);
    expect(x - player.position[0]).toBeGreaterThan(7);
    expect(Math.abs(player.position[1] - y)).toBeLessThan(0.3);
    player.face(Math.PI / 2, -0.8);
    run(player, 1);
    expect(player.position[1]).toBeLessThan(y - 2);
    expect(player.swimming).toBe(true);
  });
});

describe('the view bob', () => {
  /** The lowest and highest the bob's dip and sway reach over a second. */
  const reach = (player: playerOf.Player) => {
    let [dip, sway] = [0, 0];
    for (let n = 0; n < 60; n++) {
      player.update(1 / 60);
      dip = Math.min(dip, player.bob[1]);
      sway = Math.max(sway, Math.abs(player.bob[0]));
    }
    return { dip, sway };
  };

  it('dips and sways with the steps, more in a sprint, holds still standing, and strokes under the water', () => {
    const player = walker();
    const still = reach(player);
    expect(Math.abs(still.dip) + still.sway).toBe(0);
    player.keys.add('KeyW');
    const walking = reach(player);
    player.keys.add('ShiftLeft');
    player.position.splice(0, 3, 0.5, 10, 0.5);
    const sprinting = reach(player);
    expect(walking.dip).toBeLessThan(-0.05);
    expect(walking.sway).toBeGreaterThan(0.02);
    expect(sprinting.dip).toBeLessThan(walking.dip * 1.2);

    const diver = floater();
    diver.face(Math.PI / 2, -0.8);
    diver.keys.add('KeyW').add('ShiftLeft');
    run(diver, 1);
    expect(reach(diver).dip).toBeLessThan(-0.04);
  });
});

describe('running water', () => {
  it('carries a body at its speed, which a sprint swims against and a plain stroke cannot', () => {
    const carried = floater([4, 0, 0]);
    const x = carried.position[0];
    run(carried, 1);
    expect(carried.position[0] - x).toBeCloseTo(4, 0);

    for (const [sprint, way] of [
      [false, 1],
      [true, -1],
    ] as const) {
      const swimmer = floater([5, 0, 0]);
      swimmer.face(Math.PI / 2, 0);
      swimmer.keys.add('KeyW');
      if (sprint) swimmer.keys.add('ShiftLeft');
      const from = swimmer.position[0];
      run(swimmer, 2);
      expect(Math.sign(swimmer.position[0] - from)).toBe(way);
    }
  });

  it('pushes a body down under a fall pouring onto it', () => {
    const player = floater([0, -3, 0]);
    expect(player.eye[1]).toBeLessThan(20 - DRAFT);
  });
});
