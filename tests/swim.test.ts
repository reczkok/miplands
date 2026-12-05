import { describe, expect, it } from 'vitest';
import { DRAFT } from '../src/world/cells.ts';
import * as playerOf from '../src/sim/player.ts';

/** A pool with its floor at 10 and its surface `DRAFT` under 20, as the sea's, and a bank `high` cells over 20 east of x 5. */
function pool(high: number) {
  const solid = (x: number, y: number, _z: number) => y < 10 || (x >= 5 && y < 20 + high);
  return {
    solid,
    water: (x: number, y: number, z: number) => (y < 20 - DRAFT && !solid(Math.floor(x), Math.floor(y), Math.floor(z)) ? 20 - DRAFT : null),
  };
}

/** A body under the water at x 2.5, facing the bank. */
function swimmer(high: number) {
  const player = playerOf.create(pool(high));
  player.position.splice(0, 3, 2.5, 15, 0.5);
  player.face(-Math.PI / 2, 0);
  return player;
}

function run(player: playerOf.Player, seconds: number, each = () => {}) {
  for (let n = 0; n < seconds * 60; n++) {
    player.update(1 / 60);
    each();
  }
}

describe('swimming', () => {
  it('rises steadily with Space held, then floats at the surface with the eye out', () => {
    const player = swimmer(1);
    player.keys.add('Space');
    let left = false;
    run(player, 6, () => (left ||= !player.swimming));
    expect(left).toBe(false);
    player.keys.delete('Space');
    run(player, 2, () => (left ||= !player.swimming));
    let lowest = Infinity;
    let highest = -Infinity;
    run(player, 4, () => {
      left ||= !player.swimming;
      lowest = Math.min(lowest, player.eye[1]);
      highest = Math.max(highest, player.eye[1]);
    });
    expect(left).toBe(false);
    expect(lowest).toBeGreaterThan(20.1);
    expect(highest - lowest).toBeLessThan(0.3);
  });

  it.each([false, true])('climbs out onto a bank a cell over the water by walking at it (Space: %s)', (space) => {
    const player = swimmer(1);
    player.keys.add('Space');
    run(player, 4);
    if (!space) player.keys.delete('Space');
    player.keys.add('KeyW');
    run(player, 3);
    expect(player.position[0]).toBeGreaterThan(5.3);
    expect(player.position[1]).toBeGreaterThanOrEqual(21);
    expect(player.swimming).toBe(false);
  });

  it('cannot climb a bank two cells over the water', () => {
    const player = swimmer(2);
    player.keys.add('KeyW');
    player.keys.add('Space');
    run(player, 6);
    expect(player.position[0]).toBeLessThan(5);
  });
});
