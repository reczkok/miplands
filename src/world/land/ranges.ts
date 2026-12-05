import { randf } from '@typegpu/noise';
import { d, std } from 'typegpu';
import * as perlin from '../perlin.ts';
import { ALPINE, carved, kept, strata, STRATA, stratumOf } from './relief.ts';

/**
 * Mountain ranges: belts that rise from the lowland through foothills to ridged peaks, in spires,
 * domes or tables by region, cut by U-shaped valleys and eroded into gullies and spurs down the fall
 * line at every scale.
 */

/**
 * Mountain ranges: belts whose spine's noise runs this many cells along and across, how high
 * their massif stands at a saddle and on a crest, how high their ridged peaks rise over it, and
 * the foothills' swell where a belt rises from the lowland. The belts shift so one rises across
 * the lake from the start.
 */
const RANGES = { shift: d.vec2f(0, 11900), along: 16000, across: 4200, saddle: 420, crest: 1000, peaks: 540, hills: 90, top: 1400 };
/**
 * A range's character changes by region over this many cells: jagged spires and big walls, broad
 * glaciated domes, or tables on sheer walls.
 */
const CHARACTER = 7000;
/**
 * Gullies and spurs: the longest wavelength the land erodes in, each next half as long, how many,
 * the relief of each as a share of its wavelength, so a range is rough at every scale, how much
 * an octave gives way to the slope it lands on, and the finest two on walls, the share of its slope that steers the next, and
 * how strongly the far land shades them on soft ground.
 */
export const GULLIES = { longest: 700, octaves: 4, relief: 0.3, damped: 0.4, walls: 1.5, branch: 0.15, soft: 0.3 };
/** The cells across which the fall line is measured. */
const FALL = 320;
/**
 * U-shaped valleys along the zero lines of two fields: how far from its line, in the field's
 * own value, a main valley's flat floor reaches and its walls rise into the land; a tributary's;
 * a main valley's floor over the lowland at the belt's edge and at its heart, and how much higher
 * a tributary's lies, so it hangs over a main valley where it meets one. Measured in the field's
 * value rather than in cells, a valley widens where its field flattens out instead of leaving
 * land standing where a distance from the gradient would run off to infinity.
 */
const VALLEYS = { main: [0.04, 0.45] as const, tributary: [0.03, 0.33] as const, low: 30, deep: 260, hangs: 140 };

/** A point of the noise turned to a mountain belt's axis. */
const turned = (q: d.v2f) => {
  'use gpu';
  return d.vec2f(q.x * 0.8139 - q.y * 0.581, q.x * 0.581 + q.y * 0.8139);
};

/**
 * A range at a warped point: how far into its heart the
 * point lies, from 0 off any to 1, how far into its foothills, the height it rises over the
 * lowland, and how far onto a valley's floor it lies.
 */
const Range = d.struct({ core: d.f32, foot: d.f32, rise: d.f32, floor: d.f32 });

/** How far a point lies in each character's country, from 0 to 1: spires, domes and tables. */
const characterOf = (q: d.v2f) => {
  'use gpu';
  const temper = perlin.sample(q / CHARACTER + 31.7);
  const tables = std.smoothstep(0.1, 0.2, perlin.sample(q / CHARACTER + 71.1));
  const spires = std.smoothstep(0.06, 0.18, temper) * (1 - tables);
  const domes = (1 - std.smoothstep(-0.18, -0.06, temper)) * (1 - tables);
  return d.vec3f(spires, domes, tables);
};

/**
 * A range's shape over the lowland before it erodes: a broad massif that sags into saddles, ridged
 * spines up to pyramidal peaks, a profile that hollows its flanks into wide valleys under sharp
 * summits, tables in their country, and the U-shaped valleys carved through it all.
 */
const shapeOf = (q: d.v2f, country: number, character: d.v3f, spacing: number) => {
  'use gpu';
  const r = turned(q);
  // Belts meander and break off, so ranges end in foothills rather than running on as stripes
  const bent = r + d.vec2f(0, perlin.sample(q / 7000 + 2.2) * RANGES.across * 0.7);
  const across = std.abs(perlin.sample(bent / d.vec2f(RANGES.along, RANGES.across) + 11.7));
  const runs = std.smoothstep(0, 0.25, perlin.sample(q / 7000 + 61.3) + country * 0.15) * (0.35 + 0.65 * country);
  const core = (1 - std.smoothstep(0.03, 0.45, across)) * runs;
  const foot = (1 - std.smoothstep(0.03, 0.7, across)) * runs;
  const crest = std.smoothstep(-0.35, 0.35, perlin.sample(r / d.vec2f(5200, 2600) + 5.1));
  const massif = std.pow(core, 1.4) * std.mix(RANGES.saddle, RANGES.crest, crest);
  // Ridged spines, the first stretched along the axis, each finer octave sharpest where the one
  // before it crests, so arêtes run up to pyramidal peaks
  let ridge = d.f32(0);
  let weight = d.f32(1);
  let amplitude = d.f32(0.5);
  let scale = d.vec2f(3200, 1400);
  let point = std.copy(r);
  for (let octave = 0; octave < 3; octave++) {
    const line = 1 - std.abs(perlin.sample(point / scale + d.f32(octave) * 17.3 + 43.2));
    const sharp = line * line * weight;
    ridge += sharp * amplitude * kept(scale.y, spacing);
    weight = std.saturate(sharp * 1.6);
    amplitude *= 0.5;
    scale = d.vec2f(scale.y * 1.1, scale.y * 0.5);
    point = std.copy(q);
  }
  const hills = foot * (1 - core) * (perlin.sample(q / 700 + 3.9) * 0.5 + 0.5) * RANGES.hills;
  const peaks = RANGES.peaks * (1 + 0.5 * character.x - 0.7 * character.y);
  let rise = massif + core * core * ridge * peaks + hills + foot * 30;
  // Concave under spires, so summits sharpen and valleys open wide; convex under domes
  const profile = 1.35 + 0.35 * character.x - 0.6 * character.y;
  rise = RANGES.top * std.pow(std.max(rise, 1e-3) / RANGES.top, profile);
  // Tables: in their country the heart of a range stands in flat tops on sheer walls, in tiers
  const block = std.smoothstep(0.04, 0.1, perlin.sample(q / 1300 + 77.7) + core - 0.8);
  const table = strata(core * (560 + 240 * perlin.sample(q / 4000 + 9.1)), d.f32(70));
  rise = std.mix(rise, std.mix(rise * 0.45, std.max(rise * 0.45, table), block), character.z);
  // Valleys: tributaries first, then the main ones, deeper, so a tributary's floor ends high on a
  // main valley's wall
  const main = std.abs(perlin.sample(q / d.vec2f(2800, 2000) + 37.9));
  const tributary = std.abs(perlin.sample(q / d.vec2f(1100, 800) + 52.3));
  const low = std.mix(VALLEYS.low, VALLEYS.deep, core);
  const mainFloor = d.f32(VALLEYS.main[0]);
  const tributaryFloor = d.f32(VALLEYS.tributary[0]);
  rise = std.mix(rise, std.min(rise, low + VALLEYS.hangs * (0.4 + core)), carved(tributary, tributaryFloor, d.f32(VALLEYS.tributary[1])) * core);
  rise = std.mix(rise, std.min(rise, low), carved(main, mainFloor, d.f32(VALLEYS.main[1])) * foot);
  const floor = std.max(carved(main, mainFloor, mainFloor * 1.5) * foot, carved(tributary, tributaryFloor, tributaryFloor * 1.5) * core);
  return Range({ core, foot, rise, floor });
};

/**
 * Gullies and spurs a wavelength apart, running down the fall line: kernels on a grid of the
 * wavelength, each a wave across the slope measured from its own jittered centre, so its phase
 * never reaches further than a kernel, blended by distance. Returns the height, from -1 to 1, and
 * its gradient per cell.
 */
export const gulliesAt = (q: d.v2f, wavelength: number, across: d.v2f) => {
  'use gpu';
  const p = q / wavelength;
  const home = std.floor(p);
  let sum = d.vec3f();
  let weights = d.f32(0);
  for (let n = 0; n < 9; n++) {
    const cell = home + d.vec2f(d.f32(n % 3) - 1, d.f32(std.intdiv(n, 3)) - 1);
    randf.seed3(d.vec3f(cell, wavelength));
    const to = p - cell - d.vec2f(randf.sample(), randf.sample());
    const weight = std.exp(-3 * std.dot(to, to));
    const phase = std.dot(to, across) * 2 * Math.PI;
    sum += d.vec3f(std.cos(phase), across * (-std.sin(phase) * ((2 * Math.PI) / wavelength))) * weight;
    weights += weight;
  }
  return sum / weights;
};

/**
 * A range at a warped point over a lowland `low` high, as `lowlandOf` gives it: how far into its
 * heart and foothills the point lies, the height it rises over the lowland, and how far onto a
 * valley's floor. Its flanks erode into gullies and spurs at every scale down the fall line,
 * branching as each finer octave follows the slopes the ones before it left; bare and steep rock
 * breaks in cliff bands. Octaves finer than `spacing` fade,
 * while the fall line is the same at every spacing, so every level agrees on the gullies.
 */
export const rangeOf = (at: d.v2f, low: d.v3f, spacing: number) => {
  'use gpu';
  const q = at + RANGES.shift;
  const character = characterOf(q);
  // The range at the point, then its rise at the finest spacing there and a fall's step east and
  // north, from one call: phone compilers inline each call of the shape, so four calls compiled
  // four copies of it into every shader that generates land
  let range = Range();
  let base = d.f32(0);
  let east = d.f32(0);
  let north = d.f32(0);
  for (let n = 0; n < 4; n++) {
    if (n === 1 && spacing === 1) {
      base = range.rise;
      continue;
    }
    const at = std.select(q + d.vec2f(std.select(d.f32(0), d.f32(FALL), n === 2), std.select(d.f32(0), d.f32(FALL), n === 3)), q, n < 2);
    const shaped = shapeOf(at, low.z, character, std.select(d.f32(1), spacing, n === 0));
    if (n === 0) {
      range = Range(shaped);
      if (range.foot < 1e-3) break;
    } else if (n === 1) base = shaped.rise;
    else if (n === 2) east = shaped.rise;
    else north = shaped.rise;
  }
  if (range.foot < 1e-3) return range;
  let slope = d.vec2f(east - base, north - base) / FALL;
  // Gullies cut slopes, not flats: valley floors, table tops and the lowland stay calm
  const reach =
    std.smoothstep(0.02, 0.25, range.foot) * (1 - range.floor) * std.smoothstep(0.03, 0.3, std.length(slope)) *
    (1 + 0.35 * character.x - 0.6 * character.y);
  let rugged = d.f32(0);
  let wavelength = d.f32(GULLIES.longest);
  let flow = std.copy(slope);
  for (let octave = 0; octave < GULLIES.octaves; octave++) {
    // Each finer octave runs down the fall line the ones before it left, but only a share of
    // theirs steers it, and it fades where the flow stalls, so it never spins round a peak or a pit
    const fall = flow / std.max(std.length(flow), 1e-4);
    const gully = gulliesAt(q, wavelength, d.vec2f(-fall.y, fall.x));
    // Each octave weighs less where the land is already steep, so slopes never stack into walls;
    // the finest weigh much less, so steep walls stay solid and spurs end in broad horns
    const damped = std.select(d.f32(GULLIES.damped), d.f32(GULLIES.walls), octave >= 2);
    const relief = (wavelength * GULLIES.relief * reach * std.smoothstep(0.1, 0.5, std.length(flow))) / (1 + damped * std.dot(slope, slope));
    rugged += gully.x * relief * kept(wavelength, spacing);
    slope += gully.yz * relief;
    flow += gully.yz * relief * GULLIES.branch;
    wavelength *= 0.5;
  }
  let rise = range.rise + rugged;
  // Cliff bands: where the rock is bare or steep, each stratum stands as a cliff over its top
  // fifth on a ledge below it
  const height = low.x + rise;
  const bare = std.smoothstep(ALPINE.treeline - 60, ALPINE.treeline + 80, height);
  const steep = std.length(slope);
  const banded = std.max(bare * std.smoothstep(0.3, 0.9, steep) * 0.6, std.smoothstep(0.8, 1.6, steep)) * std.smoothstep(0.05, 0.3, range.foot) * kept(STRATA.band * 2, spacing);
  const tread = stratumOf(height, q);
  const stepped = std.floor(tread) + std.smoothstep(0.78, 0.96, std.fract(tread));
  rise += (stepped - tread) * STRATA.band * banded;
  return Range({ core: range.core, foot: range.foot, rise, floor: range.floor });
};
