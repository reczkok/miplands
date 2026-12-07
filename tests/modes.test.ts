import { describe, expect, it } from 'vitest';
import { CLASSES, INPUTS, MODES, matches, ROWS, transition } from '../src/sim/modes.ts';
import * as playerOf from '../src/sim/player.ts';

describe('the transition table', () => {
  it('matches every key with exactly one row, and every row with some key', () => {
    const used = new Set<string>();
    for (const mode of MODES) {
      for (const klass of CLASSES) {
        for (const input of INPUTS) {
          for (const falling of [false, true]) {
            const key = { mode, class: klass, input, falling };
            const rows = ROWS.filter((row) => matches(row, key));
            expect(
              rows.map((row) => row.name),
              JSON.stringify(key),
            ).toHaveLength(1);
            expect(transition(key)).toBe(rows[0]);
            used.add(rows[0]!.name);
          }
        }
      }
    }
    expect([...used].sort()).toEqual(ROWS.map((row) => row.name).sort());
  });
});

/** A body on open wings at a point, on a course, looking east at a pitch. */
function glider(world: playerOf.World, at: [number, number, number], course: [number, number, number], pitch: number) {
  const player = playerOf.create(world);
  player.position.splice(0, 3, ...at);
  player.face(-Math.PI / 2, pitch);
  player.openWings(course);
  return player;
}

describe('the rows that change what the body does', () => {
  it('G3: a roof met climbing on wings keeps them open', () => {
    // A slab over y 20, the ground far below
    const player = glider({ solid: (_x, y) => y < -50 || y === 20, water: () => null }, [0.5, 17, 0.5], [12, 9, 0], 0.6);
    let touched = false;
    for (let n = 0; n < 30; n++) {
      player.update(1 / 60);
      touched ||= player.position[1] + 0.6 >= 20;
      expect(player.gliding).toBe(true);
    }
    expect(touched).toBe(true);
  });

  it('G2: wings landing in rising warm air land', () => {
    const player = glider({ solid: (_x, y) => y < 10, water: () => null, updraft: () => 2 }, [0.5, 11.5, 0.5], [12, -6, 0], -0.5);
    let landed = false;
    for (let n = 0; n < 60; n++) {
      player.update(1 / 60);
      landed ||= player.grounded;
    }
    expect(landed).toBe(true);
    expect(player.gliding).toBe(false);
  });

  it('G4: wings diving into water carry half their course in', () => {
    // A lake from y 0 up to 20, its floor at 0
    const surface = (y: number) => (y >= 0 && y < 20 ? 20 : undefined);
    const player = glider({ solid: (_x, y) => y < 0, water: (_x, y) => surface(y) ?? null }, [0.5, 21, 0.5], [50, -10, 0], -0.5);
    let entered: number | undefined;
    for (let n = 0; n < 120; n++) {
      player.update(1 / 60);
      if (entered === undefined && player.swimming) entered = player.position[0];
    }
    expect(entered).toBeDefined();
    expect(player.gliding).toBe(false);
    // 25 cells a second fading at 5 a second coasts 5 cells
    expect(player.position[0] - entered!).toBeGreaterThan(4);
    expect(player.position[0] - entered!).toBeLessThan(5.5);
  });

  it('preserves ballistic momentum when folding wings, converts dive speed on reopen, and brakes on S', () => {
    const sky = { solid: (_x: number, y: number) => y < 0, water: () => null };
    const player = glider(sky, [0.5, 220, 0.5], [40, 0, 0], 0);
    // Tap Space to fold wings mid-flight: horizontal speed stays ballistic instead of slamming to a stop
    player.keys.add('Space');
    player.update(1 / 60);
    player.keys.delete('Space');
    expect(player.gliding).toBe(false);
    const xFold = player.position[0];
    for (let n = 0; n < 45; n++) player.update(1 / 60); // 0.75s steepening ballistic drop
    expect(player.position[0] - xFold).toBeGreaterThan(24);
    // Tap Space to snap wings back open while looking level: dive speed converts into forward speed
    player.face(-Math.PI / 2, 0.15);
    player.keys.add('Space');
    player.update(1 / 60);
    player.keys.delete('Space');
    expect(player.gliding).toBe(true);
    const afterOpen = Math.hypot(player.velocity[0], player.velocity[2]);
    expect(afterOpen).toBeGreaterThan(36);
    // Holding S flares the wings and brakes faster than coasting
    const coast = glider(sky, [0.5, 220, 0.5], [55, 0, 0], 0);
    const brake = glider(sky, [0.5, 220, 0.5], [55, 0, 0], 0);
    brake.keys.add('KeyS');
    for (let n = 0; n < 60; n++) {
      coast.update(1 / 60);
      brake.update(1 / 60);
    }
    expect(brake.flare).toBeGreaterThan(0.9);
    expect(Math.hypot(...brake.velocity)).toBeLessThan(Math.hypot(...coast.velocity) * 0.85);
  });
});
