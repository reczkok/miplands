import { recordingRoot } from '@typegpu/kit/testing';
import { expect, it } from 'vitest';
import type { Shape } from '../src/world/blocks.ts';
import * as brushesOf from '../src/tools/brushes.ts';
import type { Tick } from '../src/tools/brushes.ts';
import { Kind } from '../src/world/cells.ts';
import { faceNear, hashOf, landOf, seeded, worldBlocks } from './brushworld.ts';

/**
 * The shapes of 24 seeded sphere ticks, in strokes of one to three, both ways, radii from 1 to 48
 * and all six frames, in the volume and past it on the maps: hashed against what rc 937a1d6's
 * rules lay with raise gone, which d61d181 gave alike, less the cells under the bedrock its spheres
 * marked and the stamps never laid. Smooth's strokes came between them, and are drawn and dropped
 * so the sphere's land where they were. Any drift in the sphere's shapes fails it.
 */
const RADII = [1, 2, 3.5, 4.7, 8, 13.8, 16, 26, 48];

/** The hashes 937a1d6 gave, a tick each in order, but for the three r48 adds' bedrock cells. */
const EXPECTED: string[] = [
  'sphere+ r48 f0: b8663a01',
  'sphere+ r48 f0: 3164e818',
  'sphere- r16 f2 maps: fdc75470',
  'sphere+ r1 f4: b0530fa3',
  'sphere- r16 f1: 357b8779',
  'sphere- r16 f1: c1537682',
  'sphere- r16 f1: 77faa7f7',
  'sphere+ r13.8 f3: aa9b5c6f',
  'sphere+ r13.8 f3: 47636f50',
  'sphere- r13.8 f5: 9c8b8566',
  'sphere- r13.8 f5: 1c8bfdb3',
  'sphere- r13.8 f5: a3eac8ec',
  'sphere+ r26 f2 maps: b27428d1',
  'sphere+ r26 f2 maps: 29812b5c',
  'sphere+ r26 f2 maps: 8115c973',
  'sphere- r48 f4: 4c035787',
  'sphere- r48 f4: 8d6bfbc8',
  'sphere+ r16 f0: afdf3d90',
  'sphere- r26 f3: 82caaa7b',
  'sphere- r26 f3: 6230f56e',
  'sphere- r26 f3: 2a634885',
  'sphere+ r16 f5: 453c0a29',
  'sphere+ r16 f5: e4aefbb2',
  'sphere- r48 f1: edfe1717',
];

it('lays the shapes rc 937a1d6 laid, tick for tick', () => {
  const { root } = recordingRoot();
  const blocks = worldBlocks();
  let laid: readonly Shape[] = [];
  const land = landOf(blocks, (shapes) => (laid = shapes));
  const brushes = brushesOf.create(root, land);
  const random = seeded(0x5eed);
  const hashes: string[] = [];
  for (let n = 0; hashes.length < EXPECTED.length; n += 2) {
    // Smooth's stroke's five draws
    if (n > 0) for (let draw = 0; draw < 5; draw++) random();
    const brush = 'sphere';
    const frame = (n + Math.floor(n / 6)) % 6;
    const past = frame === 2 && n % 2 === 0;
    // Undersides are the deck's, from x 90 to 110 and z 20 to 40
    const [x, z] = [12 + Math.floor(random() * 104), 12 + Math.floor(random() * 104)];
    const target = faceNear(land, frame, past ? 150 + (x % 80) : frame === 3 ? 92 + (x % 16) : x, frame === 3 ? 22 + (z % 16) : z);
    const base = {
      brush,
      target,
      radius: RADII[Math.floor(random() * RADII.length)]!,
      strength: [0.25, 0.5, 1][Math.floor(random() * 3)]!,
      inverse: Math.floor(n / 2) % 2 === 1,
      kind: Kind.stone,
    };
    const strokes = 1 + Math.floor(random() * 3);
    for (let k = 0; k < strokes && hashes.length < EXPECTED.length; k++) {
      const tick: Tick = {
        ...base,
        target: { ...target, [frame >> 1 === 0 ? 'z' : 'x']: target[frame >> 1 === 0 ? 'z' : 'x'] + k },
        ...(k === 1 ? { times: 2 } : {}),
      };
      laid = [];
      brushes.apply(tick);
      blocks.work();
      hashes.push(`${brush}${tick.inverse ? '-' : '+'} r${tick.radius} f${frame}${past ? ' maps' : ''}: ${hashOf(laid)}`);
    }
    brushes.lift();
  }
  expect(hashes).toEqual(EXPECTED);
});
