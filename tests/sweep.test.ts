import { describe, expect, it } from 'vitest';
import * as playerOf from '../src/sim/player.ts';

const { RADIUS } = playerOf;

describe('the half-open face helpers', () => {
  it.each([7, -3, 1024, 4000.5, 1e-9])('below and above give the last place short of a face at %d', (face) => {
    for (const reach of [RADIUS, 1.75, 0.6, 0]) {
      const p = playerOf.below(face, reach);
      expect(p + reach).toBeLessThanOrEqual(face);
      expect(p + Number.EPSILON * Math.max(1, Math.abs(p)) * 2 + reach).toBeGreaterThan(face);
      const q = playerOf.above(face, reach);
      expect(q - reach).toBeGreaterThanOrEqual(face);
      expect(q - Number.EPSILON * Math.max(1, Math.abs(q)) * 2 - reach).toBeLessThan(face);
    }
  });
});

describe('swept contact', () => {
  it('stops a glide at 200 cells a second at a trunk one cell wide', () => {
    // A trunk at x 0, z 0, up to the sky; the ground far below
    const player = playerOf.create({ solid: (x, y, z) => y < -100 || (x === 0 && z === 0), water: () => null });
    player.position.splice(0, 3, -13.35, 50, 0.5);
    player.face(-Math.PI / 2, 0);
    player.openWings([200, 0, 0]);
    for (let n = 0; n < 12; n++) player.update(1 / 60);
    expect(player.position[0]).toBeLessThanOrEqual(-RADIUS);
    expect(player.position[0]).toBeGreaterThan(-RADIUS - 1e-9);
  });

  it('stops a fall at 400 cells a second on a slab one cell thick', () => {
    // A slab at y 0 over x and z near the start, nothing else above the floor far below
    const player = playerOf.create({ solid: (x, y, z) => y < -6000 || (y === 0 && Math.abs(x) < 4 && Math.abs(z) < 4), water: () => null });
    player.position.splice(0, 3, 0.5, 4013, 0.5);
    let fastest = 0;
    let last = player.position[1];
    for (let n = 0; n < 60 * 25; n++) {
      player.update(1 / 60);
      fastest = Math.max(fastest, (last - player.position[1]) * 60);
      last = player.position[1];
    }
    expect(fastest).toBeGreaterThan(330);
    expect(player.position[1]).toBe(1);
  });

  it('stands a hop exactly on the floor it left', () => {
    const player = playerOf.create({ solid: (_x, y) => y < 10, water: () => null });
    player.position.splice(0, 3, 0.5, 10, 0.5);
    player.keys.add('Space');
    player.update(1 / 60);
    player.keys.delete('Space');
    let left = false;
    for (let n = 0; n < 120; n++) {
      player.update(1 / 60);
      left ||= player.position[1] > 10.5;
    }
    expect(left).toBe(true);
    expect(player.position[1]).toBe(10);
  });
});
