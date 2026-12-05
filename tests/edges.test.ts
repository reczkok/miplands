import { d } from 'typegpu';
import { describe, expect, it } from 'vitest';
import { aerationOf, AERATES, Edge, edgeOf, HAND_OVER, riseOf } from '../src/water/edges.ts';

/** The 0:09 replay's rim: ground 152, water 0.9 deep. */
const RIM = d.vec2f(152, 152.9);

describe('edgeOf', () => {
  const lip = RIM.y;
  const crossing = (low: number) => 1 - smooth(0, HAND_OVER, RIM.x - low);
  // The lower top, then the side's kind, its sheet's foot and how far the lower surface rises up the step
  const table: [string, d.v2f, d.v2f, number, number, number][] = [
    ['level tops', RIM, d.vec2f(151, lip), Edge.submerged, lip, 1],
    ['lower top over the ground', RIM, d.vec2f(151, 152.5), Edge.submerged, lip, 1],
    ['lower top exactly at the ground', RIM, d.vec2f(151, 152), Edge.submerged, lip, 1],
    ['lower top within the hand-over', RIM, d.vec2f(151, 151.9), Edge.open, 151.9 + crossing(151.9) * (lip - 151.9), crossing(151.9)],
    ['lower top just past the hand-over', RIM, d.vec2f(151, RIM.x - HAND_OVER), Edge.open, RIM.x - HAND_OVER, 0],
    ['0:09 rim over the notch', RIM, d.vec2f(151, 151.7), Edge.open, 151.7, 0],
    ['onto dry land', RIM, d.vec2f(149.8, 149.8), Edge.open, 149.8, 0],
    ['a film on the higher', d.vec2f(152, 152.01), d.vec2f(151, 151.7), Edge.dry, 152.01, 0],
    ['dry higher', d.vec2f(152, 152), d.vec2f(150, 150.5), Edge.dry, 152, 0],
  ];
  it.each(table)('%s', (_, high, low, kind, foot, joined) => {
    for (const edge of [edgeOf(high, low), edgeOf(low, high)]) {
      expect(edge.kind).toBe(kind);
      expect(edge.lip).toBeCloseTo(high.y, 3);
      expect(edge.foot).toBeCloseTo(foot, 3);
      expect(edge.joined).toBeCloseTo(joined, 3);
    }
  });

  it('hands over without a jump as the lower top rises through the higher ground', () => {
    let last = edgeOf(RIM, d.vec2f(150, 151.5));
    for (let low = 151.5; low <= 152.2; low += 0.001) {
      const edge = edgeOf(RIM, d.vec2f(150, low));
      expect(Math.abs(edge.foot - last.foot)).toBeLessThan(0.02);
      expect(edge.foot).toBeGreaterThanOrEqual(last.foot - 1e-6);
      last = edge;
    }
    expect(last.foot).toBe(lip);
  });
});

describe('riseOf', () => {
  it('rises wholly to a lower top and up a higher one as their side is', () => {
    expect(riseOf(d.vec2f(151, 151.7), RIM)).toEqual(d.vec2f(151.7, 1));
    expect(riseOf(RIM, d.vec2f(151, 152.4))).toEqual(d.vec2f(RIM.y, 1));
    expect(riseOf(RIM, d.vec2f(151, 151.7))).toEqual(d.vec2f(151.7, 0));
  });
});

describe('aerationOf', () => {
  it('is clear under the first power and white over the second', () => {
    expect(aerationOf(1, AERATES[0])).toBe(0);
    expect(aerationOf(AERATES[1], 1)).toBe(1);
    expect(aerationOf(40, 1.2)).toBe(1);
    expect(aerationOf(8, 0.2)).toBe(0);
  });
});

function smooth(from: number, to: number, x: number) {
  const t = Math.min(Math.max((x - from) / (to - from), 0), 1);
  return t * t * (3 - 2 * t);
}
