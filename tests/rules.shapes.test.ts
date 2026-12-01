import { recordingRoot } from '@typegpu/kit/testing';
import { expect, it } from 'vitest';
import type { Shape } from '../src/blocks.ts';
import * as brushesOf from '../src/brushes.ts';
import type { Tick } from '../src/brushes.ts';
import { Kind } from '../src/cells.ts';
import { faceNear, hashOf, landOf, seeded, worldBlocks } from './brushworld.ts';

/**
 * The shapes of 40 seeded ticks, in strokes of one to three, over every land brush and its inverse,
 * radii from 1 to 48 and all six frames, in the volume and past it on the maps: hashed against
 * what rc 937a1d6 laid, less the cells under the bedrock its spheres marked and the stamps never
 * laid, and with the column brushes' tops in 64ths of a cell. Any drift in a brush's shapes fails
 * it.
 */
const RADII = [1, 2, 3.5, 4.7, 8, 13.8, 16, 26, 48];
const BRUSHES = ['sphere', 'raise', 'smooth'];

/** The hashes 937a1d6 gave, a tick each in order, but for the three r48 adds' bedrock cells and the column brushes' tops, in 64ths of a cell rounded without bias, with what follows them over the land they left. */
const EXPECTED: string[] = [
  "sphere+ r48 f0: b8663a01",
  "sphere+ r48 f0: 3164e818",
  "raise+ r3.5 f1: ea3f4491",
  "raise+ r3.5 f1: 811c9dc5",
  "smooth- r16 f2 maps: 811c9dc5",
  "sphere- r16 f3: 76baa350",
  "raise+ r1 f4: 2219fbe4",
  "smooth+ r3.5 f5: 811c9dc5",
  "sphere- r16 f1: 357b8779",
  "sphere- r16 f1: c1537682",
  "sphere- r16 f1: 77faa7f7",
  "raise- r26 f2: f936c0fd",
  "smooth+ r13.8 f3: 811c9dc5",
  "smooth+ r13.8 f3: 811c9dc5",
  "sphere+ r48 f4: f6499eed",
  "raise- r13.8 f5: 5c9d4011",
  "raise- r13.8 f5: fc87db3a",
  "raise- r13.8 f5: 7cf599ee",
  "smooth- r3.5 f0: 811c9dc5",
  "smooth- r3.5 f0: 9bf0fd4b",
  "sphere+ r26 f2 maps: b27428d1",
  "sphere+ r26 f2 maps: 29812b5c",
  "sphere+ r26 f2 maps: 8115c973",
  "raise+ r4.7 f3: 6b2300e8",
  "raise+ r4.7 f3: 49f63c30",
  "raise+ r4.7 f3: 811c9dc5",
  "smooth- r48 f4: 72e0d186",
  "smooth- r48 f4: 448fc469",
  "sphere- r1 f5: 3a4f76bc",
  "raise+ r16 f0: 4060c762",
  "smooth+ r48 f1: 9a4673b3",
  "smooth+ r48 f1: 15135e5a",
  "sphere- r26 f3: 760fbaf4",
  "sphere- r26 f3: f8d8566f",
  "sphere- r26 f3: 673efb16",
  "raise- r2 f4: 7cea36e8",
  "smooth+ r16 f5: e662d7c3",
  "smooth+ r16 f5: a7744f50",
  "sphere+ r4.7 f0: 7b475717",
  "raise- r48 f1: 36aa03e3",
];

it('lays the shapes rc 937a1d6 laid, tick for tick', () => {
  const { root } = recordingRoot();
  const blocks = worldBlocks();
  let laid: readonly Shape[] = [];
  const land = landOf(blocks, (shapes) => (laid = shapes));
  const brushes = brushesOf.create(root, land);
  const random = seeded(0x5eed);
  const hashes: string[] = [];
  for (let n = 0; hashes.length < 40; n++) {
    const brush = BRUSHES[n % 3]!;
    const frame = (n + Math.floor(n / 6)) % 6;
    const past = frame === 2 && n % 2 === 0;
    // Undersides are the deck's, from x 90 to 110 and z 20 to 40
    const [x, z] = [12 + Math.floor(random() * 104), 12 + Math.floor(random() * 104)];
    const target = faceNear(land, frame, past ? 150 + (x % 80) : frame === 3 ? 92 + (x % 16) : x, frame === 3 ? 22 + (z % 16) : z);
    const base = { brush, target, radius: RADII[Math.floor(random() * RADII.length)]!, strength: [0.25, 0.5, 1][Math.floor(random() * 3)]!, inverse: Math.floor(n / 2) % 2 === 1, kind: Kind.stone };
    const strokes = 1 + Math.floor(random() * 3);
    for (let k = 0; k < strokes && hashes.length < 40; k++) {
      const tick: Tick = { ...base, target: { ...target, [frame >> 1 === 0 ? 'z' : 'x']: target[frame >> 1 === 0 ? 'z' : 'x'] + k }, ...(k === 1 ? { times: 2 } : {}) };
      laid = [];
      brushes.apply(tick);
      blocks.work();
      hashes.push(`${brush}${tick.inverse ? '-' : '+'} r${tick.radius} f${frame}${past ? ' maps' : ''}: ${hashOf(laid)}`);
    }
    brushes.lift();
  }
  expect(hashes).toEqual(EXPECTED);
});
