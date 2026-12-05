import { describe, expect, it } from 'vitest';
import * as playerOf from '../src/sim/player.ts';

const ground = { solid: (_x: number, y: number) => y < 10, water: () => null };

/** Runs the body `frames` frames at 60 a second and gives every event it told, in order. */
function told(player: playerOf.Player, frames: number) {
  const all: playerOf.Event[] = [];
  for (let n = 0; n < frames; n++) {
    player.update(1 / 60);
    for (const event of player.events) all.push({ ...event, at: [...event.at], cell: [...event.cell] });
  }
  return all;
}

describe('what the body tells', () => {
  it('lets the wings open in a fall by 4 cells a second, where the phone button reads Wings', () => {
    const player = playerOf.create(ground);
    player.position.splice(0, 3, 0.5, 60, 0.5);
    let opens: number | undefined;
    let last = player.position[1];
    for (let n = 0; n < 60 && opens === undefined; n++) {
      player.update(1 / 120);
      if (player.can.wings) opens = (last - player.position[1]) * 120;
      last = player.position[1];
    }
    expect(opens).toBeGreaterThan(3);
    expect(opens).toBeLessThan(4);
  });

  it('tells one landing for one landing, on the floor it met at the speed it met it', () => {
    const player = playerOf.create(ground);
    player.position.splice(0, 3, 0.5, 15, 0.5);
    const events = told(player, 120);
    expect(events.map((event) => event.told)).toEqual(['landed']);
    const [landed] = events as [playerOf.Event];
    expect([landed.from, landed.to]).toEqual(['air', 'foot']);
    expect(landed.at[1]).toBe(10);
    expect(landed.cell).toEqual([0, 9, 0]);
    // Five cells down from rest reach the floor at √(2·20·5) = 14.1 cells a second
    expect(landed.speed).toBeGreaterThan(13.5);
    expect(landed.speed).toBeLessThan(14.5);
    expect(landed.time).toBeGreaterThan(Math.sqrt(0.5) - 1 / 60);
    expect(landed.time).toBeLessThan(Math.sqrt(0.5) + 1 / 60);
  });

  it('tells a jump as a jump, and its landing once', () => {
    const player = playerOf.create(ground);
    player.position.splice(0, 3, 0.5, 10, 0.5);
    told(player, 2);
    player.keys.add('Space');
    const events = told(player, 1);
    player.keys.delete('Space');
    events.push(...told(player, 90));
    expect(events.map((event) => [event.told, event.cause])).toEqual([
      ['tookOff', 'jump'],
      ['landed', 'contact'],
    ]);
  });

  it('tells a walk off an edge as a take-off', () => {
    const player = playerOf.create({ solid: (x, y) => y < (x < 1 ? 10 : 5), water: () => null });
    player.position.splice(0, 3, 0.5, 10, 0.5);
    told(player, 2);
    player.face(-Math.PI / 2, 0);
    player.keys.add('KeyW');
    const events = told(player, 60);
    expect(events.map((event) => [event.told, event.cause])).toEqual([
      ['tookOff', 'edge'],
      ['landed', 'contact'],
    ]);
  });

  it('tells flight toggled off and on under the water, and no water entered', () => {
    // A lake up to 20 over a floor at 10
    const player = playerOf.create({ solid: (_x, y) => y < 10, water: (_x, y) => (y < 20 ? 20 : null) });
    player.position.splice(0, 3, 0.5, 14, 0.5);
    const events = told(player, 30);
    expect(player.swimming).toBe(true);
    player.toggleFlying();
    events.push(...told(player, 30));
    player.toggleFlying();
    events.push(...told(player, 30));
    expect(events.map((event) => event.told)).toEqual(['enteredWater', 'flightOn', 'flightOff']);
    expect(player.swimming).toBe(true);
  });
});
