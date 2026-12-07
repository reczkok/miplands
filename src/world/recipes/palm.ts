import { Kind } from '../cells.ts';
import { add, along, builderOf, cellOf, SINK, spread, streamOf, type V3 } from './builder.ts';
import { FULL } from './schema.ts';

/** Base and tip radii in sixteenths of a cell */
const PALM_TRUNK = [6, 4] as const;
const STALK = 1.4;
const LEAFLET_FROM = 2.6;
const LEAFLETS = [0.55, 0.8] as const;

export const palm = (seed: number, way: number, lean: number) => {
  const random = streamOf(seed);
  const { built, box, limb, blob, leafBox, trunk } = builderOf(Kind.palmBark);
  const tall = 12 + Math.floor(random() * 3);
  const angle = way + (random() - 0.5) * 0.4;
  const sway = (2 + random() * 2) * (0.5 + lean);
  const at = (t: number): V3 => add([0.5, 0.6, 0.5], along(angle, sway * Math.pow(t, 1.8), (tall - 0.6) * t));

  trunk(() => {
    box([0, -SINK, 0], [1, 1, 1], FULL);
    limb(
      Array.from({ length: tall + 1 }, (_, n) => at(n / tall)),
      PALM_TRUNK[0],
      PALM_TRUNK[1],
    );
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
  // Leave two wider gaps for sky between the fronds
  const gaps = Array.from({ length: fronds }, (_, n) => (n < 2 ? 1.6 : 0.8) + random() * 0.4);
  const sum = gaps.reduce((a, b) => a + b, 0);

  const reach = angle + (random() < 0.55 ? 0 : (random() < 0.5 ? -1 : 1) * (Math.PI / 2)) + (random() - 0.5) * 0.3;
  const headings: number[] = [];
  let nextHeading = reach;
  for (let n = 0; n < fronds; n++) {
    headings.push(nextHeading);
    nextHeading += (gaps[(n + 1) % fronds]! / sum) * Math.PI * 2;
  }
  const short = headings.reduce((best, heading, n) => (Math.cos(heading - reach) < Math.cos(headings[best]! - reach) ? n : best), 1);
  const lowest = [...headings.keys()].filter((n) => n !== 0 && n !== short)[Math.floor(random() * (fronds - 2))]!;

  for (const [n, heading] of headings.entries()) {
    const long = n === 0;
    const length = (8.5 + random() * 2) * (long ? 1.3 : n === short ? 0.65 : 1);
    const rise = (56 + random() * 12) * (Math.PI / 180);
    const fall = Math.min(85, (68 + random() * 10) * (long ? 0.7 : n === lowest ? 1.08 : 1)) * (Math.PI / 180);
    const across = Math.abs(Math.cos(heading)) >= Math.abs(Math.sin(heading)) ? 2 : 0;
    let point: V3 = add(hub, [0, (spread(n, random) - 0.5) * 1.2, 0]);
    let count = 0;
    for (let s = 0; s <= length; s += 0.2) {
      const pitch = rise - (rise + fall) * (1 - Math.pow(1 - s / length, 2.2));
      point = add(point, along(heading, 0.2 * Math.cos(pitch), 0.2 * Math.sin(pitch)));
      // Leave the hub to its own cluster so the gaps between fronds stay open
      if (s < STALK) continue;
      const cell = cellOf(point);
      if (laid.has(`${cell[0]},${cell[1]},${cell[2]}`)) continue;
      leaf(...cell);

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
