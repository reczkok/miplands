import { d, std } from 'typegpu';
import * as perlin from '../perlin.ts';
import { kept, SEED } from './relief.ts';

/**
 * Big blasts' footprints: how far into a blast a point lies, broken at its edges and kept greener in
 * the lee of the land, and the colours the bands burn to.
 */

/**
 * A big blast's footprint in bands, in its reaches out from the burst once its edge is broken:
 * bare ash with nothing standing, then charred ground under bare trunks, then out to 1 a wide
 * scorched fringe where crowns thin, most burnt bare, the rest turned.
 */
export const BURNT = { bare: 0.22, charred: 0.45 };
/** How far out a blast's lobes push its outline, and how far out a lobe may still scorch, in reaches. */
const [LOBES, SCORCHES] = [0.6, 1.5];
/** How far a blast's footprint reaches at most, in its reaches: 2D Perlin noise stays within half a root of 2. */
export const BURNT_REACH = SCORCHES * (1 + LOBES * Math.SQRT1_2);
/**
 * How far into a blast a point lies, before the lee of the land: its reach, how broken its edge
 * is, and whether the land 8 cells on from the burst can still move it, which `leeOf` then adds.
 */
export const Burn = d.struct({ reach: d.f32, broken: d.f32, lee: d.bool });
/** Heat's colours out from a burst: grey ash, charcoal, scorched earth and browned turf. */
const ASHEN = d.vec3f(0.18, 0.175, 0.165);
const CHARCOAL = d.vec3f(0.05, 0.046, 0.042);
const SCORCHED = d.vec3f(0.085, 0.066, 0.05);
const BROWNED = d.vec3f(0.085, 0.072, 0.056);
/**
 * How far into a big blast's footprint a point lies, in its reaches, under 1 inside it: from
 * `blast`, the reach at which it lies from the nearest burst, the way from that burst and the
 * blast's seed. Broad lobes, two or three a blast, push its outline out and in; past the bowl
 * streaks running out from the burst break each band's edges by up to a band, and `leeOf` keeps a
 * slope that falls away from the burst, which the heat met edge-on, greener. Filtered to cells
 * `spacing` wide.
 */
export const burntOf = (blast: d.v4f, xz: d.v2f, spacing: number) => {
  'use gpu';
  const way = blast.yz;
  const lobed = blast.x / (1 + LOBES * perlin.sample(way * 0.7 + blast.w * 7.31));
  if (lobed >= SCORCHES) return Burn({ reach: lobed, broken: 0, lee: false });
  const streaks = perlin.sample(way * 14 + lobed * 0.6 + 4.1) * 0.6 + perlin.sample(way * 37 + lobed * 1.2 + 9.7) * 0.4 * kept(13, spacing);
  const fields = perlin.sample((xz + SEED) / 60 + 3.9);
  const broken = std.smoothstep(0, 0.45, lobed);
  const streaked = lobed + 0.04 * fields + broken * 0.6 * streaks;
  // Past where the lee could bring a point back in, nothing it does shows: the land ahead goes unread
  return Burn({ reach: streaked, broken, lee: streaked - 0.3 * broken < 1.15 });
};
/** A point's reach into a blast with the lee of the land `height` high there and `ahead` high 8 cells on from the burst, as `burntOf` asked for. */
export const leeOf = (burn: d.Infer<typeof Burn>, height: number, ahead: number) => {
  'use gpu';
  const lee = std.clamp((height - ahead) / 8, -1, 1);
  return burn.reach + burn.broken * 0.3 * lee;
};

/** The colour of ground a big blast burnt to `burnt` reaches out, as `burntOf` gives it, over its own `color`: each band fades into the next. */
export const heatOf = (burnt: number, color: d.v3f) => {
  'use gpu';
  let heat = std.mix(ASHEN, CHARCOAL, std.smoothstep(0.1, BURNT.bare * 1.3, burnt));
  heat = std.mix(heat, SCORCHED, std.smoothstep(BURNT.bare * 0.9, BURNT.charred * 1.1, burnt));
  heat = std.mix(heat, BROWNED, std.smoothstep(BURNT.charred * 0.9, 0.95, burnt));
  return std.mix(heat, color, std.smoothstep(0.75, 1.1, burnt));
};

/** The blast `columnAt` takes for land no blast reaches. */
export const UNBLASTED = d.vec4f(2, 0, 0, 0);
