import { Kind } from '../cells.ts';
import { add, along, builderOf, cellOf, SINK, spread, streamOf, type V3 } from './builder.ts';
import { FULL } from './schema.ts';

/** The palms of warm shores: a leaning trunk under a hub of fronds that arch and fall, built leaf cube by leaf cube. */

/** A palm trunk's radius at its foot and under its hub, in sixteenths. */
const PALM_TRUNK = [6, 4] as const;
/** How far, in cells, a palm frond runs out of the hub before its first cube, past the hub's own cell. */
const STALK = 1.4;
/** How far, in cells, a palm frond runs before its leaflets start, and the shares of its length past which they hang a cell lower, then stop. */
const LEAFLET_FROM = 2.6;
const LEAFLETS = [0.55, 0.8] as const;

/**
 * A palm leaning `lean` of the way out towards `way`: a full cell at its foot, then a square trunk of
 * thin wood narrowing to the hub, upright between whole-cell steps sideways that lean it a little more as it climbs; and six or seven fronds leaving the hub at staggered heights with gaps of sky between them, one
 * reaching long over the lean or to one side and the one across from it short, each rising briefly
 * and falling steeply far under the hub: leaf cubes stepping along its curve from the hub's edge to
 * its tip, a leaflet on both sides of every other cube, hanging lower as it falls, none at the tip.
 */
export const palm = (seed: number, way: number, lean: number) => {
  const random = streamOf(seed);
  const { built, box, limb, blob, leafBox, trunk } = builderOf(Kind.palmBark);
  const tall = 12 + Math.floor(random() * 3);
  const angle = way + (random() - 0.5) * 0.4;
  const sway = (2 + random() * 2) * (0.5 + lean);
  const at = (t: number): V3 => add([0.5, 0.6, 0.5], along(angle, sway * Math.pow(t, 1.8), (tall - 0.6) * t));
  // A full cell at its foot, then square sections through whole cells, stepping a cell sideways
  // where the lean has carried the curve over a cell's edge, each step a short level run between two
  // upright ones
  trunk(() => {
    box([0, -SINK, 0], [1, 1, 1], FULL);
    limb(Array.from({ length: tall + 1 }, (_, n) => at(n / tall)), PALM_TRUNK[0], PALM_TRUNK[1]);
  });
  const hub = at(1);
  blob(add(hub, [0, 0.3, 0]), [0.6, 0.5, 0.6], Kind.frond);
  const laid = new Set<string>();
  const leaf = (x: number, y: number, z: number) => {
    const key = `${x},${y},${z}`;
    if (laid.has(key)) return;
    laid.add(key);
    leafBox([x + 0.5, y + 0.5, z + 0.5], [0.5, 0.5, 0.5], Kind.frond);
  };
  const fronds = 6 + Math.floor(random() * 2);
  // Unequal gaps between the fronds, two of them wide enough to show sky
  const gaps = Array.from({ length: fronds }, (_, n) => (n < 2 ? 1.6 : 0.8) + random() * 0.4);
  const sum = gaps.reduce((a, b) => a + b, 0);
  // The first frond reaches long over the lean, which is the water's way, or out to one side; the
  // one most nearly across from it is short, and one of the others hangs lowest
  const reach = angle + (random() < 0.55 ? 0 : (random() < 0.5 ? -1 : 1) * (Math.PI / 2)) + (random() - 0.5) * 0.3;
  const headings: number[] = [];
  for (let n = 0, heading = reach; n < fronds; heading += (gaps[++n % fronds]! / sum) * Math.PI * 2) headings.push(heading);
  const short = headings.reduce((best, heading, n) => (Math.cos(heading - reach) < Math.cos(headings[best]! - reach) ? n : best), 1);
  const lowest = [...headings.keys()].filter((n) => n !== 0 && n !== short)[Math.floor(random() * (fronds - 2))]!;
  for (const [n, heading] of headings.entries()) {
    const long = n === 0;
    const length = (8.5 + random() * 2) * (long ? 1.3 : n === short ? 0.65 : 1);
    // Each frond leaves the hub rising, turns over within its first cell or two and falls ever
    // more steeply, its outer half 45 to 70 degrees under level, its tip far below the hub
    const [rise, fall] = [(56 + random() * 12) * (Math.PI / 180), Math.min(85, (68 + random() * 10) * (long ? 0.7 : n === lowest ? 1.08 : 1)) * (Math.PI / 180)];
    const across = Math.abs(Math.cos(heading)) >= Math.abs(Math.sin(heading)) ? 2 : 0;
    // The fronds leave the hub at heights spread over a cell
    let point: V3 = add(hub, [0, (spread(n, random) - 0.5) * 1.2, 0]);
    let count = 0;
    for (let s = 0; s <= length; s += 0.2) {
      const pitch = rise - (rise + fall) * (1 - Math.pow(1 - s / length, 2.2));
      point = add(point, along(heading, 0.2 * Math.cos(pitch), 0.2 * Math.sin(pitch)));
      // The hub's own cell stays its blob, so sky shows between the fronds
      if (s < STALK) continue;
      const cell = cellOf(point);
      if (laid.has(`${cell[0]},${cell[1]},${cell[2]}`)) continue;
      leaf(...cell);
      // A leaflet on both sides of every other cube, level over the arch, a cell lower past it as the
      // frond falls, and none near the tip
      const out = s / length;
      if (s > LEAFLET_FROM && out < LEAFLETS[1] && count++ % 2 === 0) {
        for (const side of [-1, 1]) {
          const leaflet: V3 = [...cell];
          leaflet[across] += side;
          if (out > LEAFLETS[0]) leaflet[1] -= 1;
          leaf(...leaflet);
        }
      }
    }
  }
  return built;
};
