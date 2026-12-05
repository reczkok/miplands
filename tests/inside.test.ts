import { describe, expect, it } from 'vitest';
import * as playerOf from '../src/sim/player.ts';

/** Ground under y 10, a lake up to `sea`, and cells put in later, as an undo or adopted bricks put them. */
function world(sea = 0) {
  const put = new Set<string>();
  const solid = (x: number, y: number, z: number) => y < 10 || put.has(`${x},${y},${z}`);
  return {
    put: (x: number, y: number, z: number) => void put.add(`${x},${y},${z}`),
    solid,
    water: (x: number, y: number, z: number) => (y < sea && !solid(Math.floor(x), Math.floor(y), Math.floor(z)) ? sea : null),
  };
}

/** Fills the body's column, cell 0 0, from `from` up to `to`. */
const fill = (at: ReturnType<typeof world>, from: number, to: number) => {
  for (let y = from; y < to; y++) at.put(0, y, 0);
};

describe('a solid that comes round the body', () => {
  it('lifts a walker out of a filled pit onto its surface, on foot', () => {
    const at = world();
    const player = playerOf.create(at);
    player.position.splice(0, 3, 0.5, 10, 0.5);
    player.update(1 / 60);
    fill(at, 10, 13);
    player.update(1 / 60);
    expect(player.position[1]).toBe(13);
    expect(player.grounded).toBe(true);
    expect(player.velocity[1]).toBe(0);
  });

  it('lifts a body in the air past a room too low for it, onto the slab over it', () => {
    const at = world();
    const player = playerOf.create(at);
    player.position.splice(0, 3, 0.5, 15.2, 0.5);
    player.update(1 / 60);
    // A block round the feet and, two cells over it, a slab: the room between is too low, so the body goes on top
    fill(at, 15, 16);
    fill(at, 17, 18);
    player.update(1 / 60);
    expect(player.position[1]).toBe(18);
    expect(player.grounded).toBe(true);
  });

  it('lifts a swimmer over glass set round it, into the water above, still swimming', () => {
    const at = world(20);
    const player = playerOf.create(at);
    player.position.splice(0, 3, 0.5, 12, 0.5);
    player.update(1 / 60);
    expect(player.swimming).toBe(true);
    fill(at, 12, 14);
    player.update(1 / 60);
    expect(player.position[1]).toBe(14);
    expect(player.swimming).toBe(true);
  });

  it('lifts a body on open wings onto the solid, landed', () => {
    const at = world();
    const player = playerOf.create(at);
    player.position.splice(0, 3, 0.5, 30.2, 0.5);
    player.face(0, 0);
    player.openWings([0, 0, 0]);
    player.update(1 / 60);
    const y = Math.floor(player.position[1]);
    fill(at, y - 2, y + 1);
    player.update(1 / 60);
    expect(player.position[1]).toBe(y + 1);
    expect(player.gliding).toBe(false);
    expect(player.grounded).toBe(true);
  });

  it('lifts fast flight out of a stretch of rock 600 cells thick to its top, flying', () => {
    const at = world();
    const player = playerOf.create({ ...at, roof: () => 1000 });
    player.position.splice(0, 3, 0.5, 300.2, 0.5);
    player.toggleFlying();
    player.keys.add('AltLeft');
    player.update(1 / 60);
    fill(at, 298, 900);
    player.update(1 / 60);
    expect(player.flying).toBe(true);
    expect(player.position[1]).toBe(900);
  });

  it('leaves slow flight to pass through, flying', () => {
    const at = world();
    const player = playerOf.create(at);
    player.position.splice(0, 3, 0.5, 30.2, 0.5);
    player.toggleFlying();
    player.update(1 / 60);
    const y = player.position[1];
    fill(at, Math.floor(y) - 2, Math.floor(y) + 3);
    player.update(1 / 60);
    expect(player.flying).toBe(true);
    expect(player.position[1]).toBe(y);
  });
});
