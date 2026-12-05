import { recordingRoot } from '@typegpu/kit/testing';
import { expect, it } from 'vitest';
import type { Blocks } from '../src/world/blocks.ts';
import * as brushesOf from '../src/tools/brushes.ts';
import { Kind, STOREYS, VOLUME } from '../src/world/cells.ts';
import * as sourcesOf from '../src/world/sources.ts';
import { generated, height, landOf, worldBlocks } from './brushworld.ts';
import { mound } from './mound.ts';

const PLACE = { source: { cause: 'place', edit: 1, stroke: 0 } } as const;

/** The sources over `blocks`, with lights and pours that note where they stand. */
function watched(blocks: Blocks) {
  const lights = new Set<string>();
  const pours = new Set<string>();
  const sources = sourcesOf.create(blocks, {
    light: ([x, y, z]) => (lights.add(`${x - 0.5},${y - 0.5},${z - 0.5}`), `${x - 0.5},${y - 0.5},${z - 0.5}`),
    dark: (light) => void lights.delete(light),
    warm: () => {},
    stream(x, z, pour) {
      const at = `${x - 0.5},${pour.y - 1.5},${z - 0.5}`;
      pours.add(at);
      let running = true;
      return {
        move: () => running,
        stop() {
          running = false;
          pours.delete(at);
        },
      };
    },
  });
  /** Lets a second of frames go by for the player at `at`. */
  const run = (at: readonly number[]) => {
    for (let n = 0; n < 4; n++) sources.update(0.25, at);
  };
  return { sources, lights, pours, run };
}

it.each([
  ['inside the volume', 70, false],
  ['outside the volume, undone after the volume comes to them', 300, true],
  ['outside the volume, undone before', 300, false],
] as const)('lights and pours a spring and a lamp %s, takes them with a carve and gives them back with its undo', (_, x, recentre) => {
  const { root } = recordingRoot();
  const blocks = worldBlocks();
  const { lights, pours, run } = watched(blocks);
  const brushes = brushesOf.create(root, landOf(blocks));
  const [z, far] = [40, x + 20];
  const y = height(x, z);
  const [spring, lamp, other] = [`${x},${y},${z}`, `${x + 1},${y},${z}`, `${far},${height(far, z)},${z}`];
  blocks.place([[x, y, z, Kind.spring]], PLACE);
  blocks.place([[x + 1, y, z, Kind.lamp]], PLACE);
  blocks.place([[far, height(far, z), z, Kind.lamp]], PLACE);
  blocks.work();
  run([64, 40, 64]);
  expect([[...lights].sort(), [...pours]]).toEqual([[lamp, other].sort(), [spring]]);

  // A carve over the spring and the lamp: the pour stops and the lamp goes dark, the other lamp stays lit
  brushes.apply({ brush: 'sphere', target: { x, y, z, nx: 0, ny: 1, nz: 0 }, radius: 3, strength: 1, inverse: true, kind: Kind.stone });
  brushes.lift();
  blocks.work();
  run([64, 40, 64]);
  expect([[...lights], [...pours]]).toEqual([[other], []]);

  // The volume coming to them is no change to the land
  if (recentre) {
    blocks.adopt(generated(), x - VOLUME / 2, 0, z - VOLUME / 2);
    run([x, y, z]);
    expect([[...lights], [...pours]]).toEqual([[other], []]);
  }

  brushes.undo();
  blocks.work();
  run([x, y, z]);
  expect([[...lights].sort(), [...pours]]).toEqual([[lamp, other].sort(), [spring]]);
  root.destroy();
});

it('keeps a spring standing under the volume’s floor, where the volume cannot see it', () => {
  const blocks = worldBlocks();
  blocks.adopt(new Uint8Array(VOLUME * VOLUME * STOREYS), 0, 160, 0);
  const { sources, pours, run } = watched(blocks);
  blocks.place([[64, 10, 64, Kind.spring]], PLACE);
  blocks.work();
  for (let n = 0; n < 10; n++) run([64, 200, 64]);
  expect([...pours]).toEqual(['64,10,64']);
  expect(sources.counts).toEqual({ wells: 1, pouring: 1, lamps: 0, lit: 0 });
});

it('lights the lamps nearest the player, heaped ones too once the volume shows them', () => {
  const blocks = worldBlocks();
  const { sources, lights, run } = watched(blocks);
  for (let n = 0; n < 20; n++) blocks.place([[10 + n * 5, 60, 100, Kind.lamp]], PLACE);
  blocks.work();
  run([10, 60, 100]);
  expect([...lights].sort()).toEqual(Array.from({ length: 16 }, (_, n) => `${10 + n * 5},60,100`).sort());
  run([120, 60, 100]);
  expect([...lights]).not.toContain('10,60,100');
  expect([...lights]).toContain('105,60,100');

  // A heap of lamps fills only the air, so past the volume its lamps wait until a volume shows them
  const [hx, hz] = [400, 40];
  blocks.stamp([mound([hx + 0.5, height(hx, hz), hz + 0.5], 3, Kind.lamp)]);
  blocks.work();
  run([hx, 60, hz]);
  expect(sources.counts.lamps).toBe(20);
  blocks.adopt(generated(), hx - VOLUME / 2, 0, hz - VOLUME / 2);
  run([hx, 60, hz]);
  expect(sources.counts.lamps).toBeGreaterThan(20);
  expect([...lights].every((at) => Number(at.split(',')[0]) >= hx - 8)).toBe(true);
});
