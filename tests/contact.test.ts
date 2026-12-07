import { describe, expect, it } from 'vitest';
import * as playerOf from '../src/sim/player.ts';

/** Water from the floor at 10 up to 11, dry from 11 to 13, and an upper deck's water from 13 to 16. */
const top = (y: number) => (y >= 10 && y < 11 ? 11 : y >= 13 && y < 16 ? 16 : null);
const decks = {
  solid: (_x: number, y: number) => y < 10,
  water: (_x: number, y: number) => top(y),
  wet: (_x: number, y: number) => top(y) !== null,
};

describe('contact reads', () => {
  it('reads the water holding the feet under a deck with a dry gap: a cell deep, lifted with the eye out and never out of it', () => {
    const player = playerOf.create(decks);
    player.position.splice(0, 3, 0.5, 10, 0.5);
    player.update(1 / 60);
    expect(player.depth).toBe(1);
    player.keys.add('Space');
    let highest = 0;
    for (let n = 0; n < 180; n++) {
      player.update(1 / 60);
      expect(player.swimming).toBe(true);
      highest = Math.max(highest, player.position[1]);
    }
    expect(highest).toBeLessThan(11 - 0.8 + 0.1);
  });

  it('holds the last answer where the world has none, its surface where it was', () => {
    let known = true;
    const player = playerOf.create({ solid: (_x, y) => y < 0, water: (_x, y) => (known ? (y < 20 ? 20 : null) : undefined) });
    player.position.splice(0, 3, 0.5, 18, 0.5);
    for (let n = 0; n < 60; n++) player.update(1 / 60);
    expect(player.swimming).toBe(true);
    const depth = player.depth;
    known = false;
    for (let n = 0; n < 60; n++) {
      player.update(1 / 60);
      expect(player.swimming).toBe(true);
      expect(player.depth).toBeCloseTo(20 - player.position[1], 9);
    }
    expect(Math.abs(player.depth - depth)).toBeLessThan(0.3);
  });
});
