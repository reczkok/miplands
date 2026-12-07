import { randf } from '@typegpu/noise';
import { d, std, tgpu } from 'typegpu';
import { CEILING, Kind, SEA } from '../cells.ts';
import * as perlin from '../perlin.ts';
import { aridOf, countryOf, lowlandOf, plateauAndSeaOf } from './countries.ts';
import { BANK, tarnAt, VOLCANO_CELL, volcanoOf } from './landmarks.ts';
import { rangeOf } from './ranges.ts';
import { ALPINE, damped, kept, SEED, strata, warped } from './relief.ts';

export const Ground = d.struct({
  height: d.f32,
  kind: d.u32,
  dry: d.f32,
  forest: d.f32,
  pond: d.f32,
  lakes: d.f32,
  warm: d.f32,
  floor: d.vec2f,
});

const FLOOR_FIELD = { broad: 41, fine: 9, damp: 27 };
/** x is the litter cover fraction, y the moss fraction within that cover */
const floorOf = (p: d.v2f, forest: number, dry: number, spacing: number) => {
  'use gpu';
  const keepBroad = kept(FLOOR_FIELD.broad, spacing);
  const keepFine = kept(FLOOR_FIELD.fine, spacing);
  const keepDamp = kept(FLOOR_FIELD.damp, spacing);
  const broad = perlin.sample(p / FLOOR_FIELD.broad + 13.1) * keepBroad;
  const fine = perlin.sample(p / FLOOR_FIELD.fine + 5.7) * keepFine;
  const litter = forest * 1.8 - 0.56 + 0.32 * broad + 0.2 * fine;
  const damp = perlin.sample(p / FLOOR_FIELD.damp + 31.7) * keepDamp * 0.9 + 0.25 * fine + (0.3 - dry) * 0.8 + forest * 0.2 - 0.58;
  // Widen the transition as detail falls below the sampling frequency
  const softLitter = 0.32 * (1 - keepBroad) + 0.2 * (1 - keepFine) + 1e-3;
  const softDamp = 0.9 * (1 - keepDamp) + 0.25 * (1 - keepFine) + 1e-3;
  return d.vec2f(std.smoothstep(-softLitter, softLitter, litter), std.smoothstep(-softDamp, softDamp, damp));
};

const CANYONS = { table: 210, tier: 30, steps: 4, spread: 0.3 };
const CLAY = { stands: 12, feather: 4 };
const BASALT = { level: 40, reach: 6, feather: 3, broken: 8, pockets: 0.2, wooded: 0.2 };

const FEATURE_CELL = 896;
const BOULDER = 12;
const SHRUB = 5;
const SPIRE = 150;

export const groundAt = tgpu.fn(
  [d.vec2f, d.f32],
  Ground,
)((xz, spacing) => {
  'use gpu';
  const p = xz + SEED;
  // Warp once so shorelines, ranges and canyons bend together
  const q = warped(p);
  const patchy = perlin.sample(q / 140 + 21.9);

  const country = countryOf(q);
  const low = lowlandOf(q, country);
  const inland = low.y;
  const knoll = perlin.sample(q / 61 + 19.7) * kept(61, spacing);
  let height = low.x + inland * knoll * 4;

  const range = rangeOf(q, low, spacing);
  const core = range.core;
  height += range.rise;

  const table = plateauAndSeaOf(q).x * inland * (1 - range.foot);
  const tiers = strata(150 + 50 * perlin.sample(q / 1400 + 3.3) + 12 * perlin.sample(q / 300 + 8.8), d.f32(24));
  height = std.mix(height, std.max(height, SEA + tiers), table);

  const arid = aridOf(q, inland, range.foot, country);
  const dry = arid.x;
  const plateau = arid.y;
  const shelf = strata(84 + 26 * perlin.sample(q / 600 + 21.9), d.f32(12));
  const lower = height;
  height = std.mix(height, std.max(height, shelf), plateau);

  const highland = std.smoothstep(0.35, 0.65, country.x * inland) * (1 - range.foot);
  const tableland = strata(
    SEA + CANYONS.table + 70 * perlin.sample(q / 2000 + 4.1) + 20 * perlin.sample(q / 500 + 1.1),
    d.f32(CANYONS.tier),
  );
  height = std.mix(height, std.max(height, tableland), highland);
  const risen = height - lower;

  // Divide the field value by its gradient magnitude to approximate distance to the canyon centreline in cells
  const line = perlin.sampleWithGradient(q / d.vec2f(1000, 700) + 83.1);
  const gradient = line.yz / d.vec2f(1000, 700);
  const main = std.abs(line.x) / std.max(std.length(gradient), 1 / 1500);
  const side = perlin.sampleWithGradient(q / d.vec2f(900, 650) + 19.9);
  const sideApart = std.abs(side.x) / std.max(std.length(side.yz / d.vec2f(900, 650)), 1 / 1200);
  const apart = std.select(main, std.min(main, sideApart * 1.4), highland > 0.5);

  // Limit cuts to low ground so a range cannot end in vertical canyon walls
  const reaches =
    inland *
    std.smoothstep(0.08, 0.35, dry) *
    (1 - range.foot) *
    (1 - std.smoothstep(SEA + 80, SEA + 220, lower)) *
    std.max(std.smoothstep(0.02, 0.2, perlin.sample(q / 2400 + 17.7)), country.x);
  const floor = SEA + 6 + 3 * perlin.sample(q / 400 + 2.2);
  const shoulder = (1 - std.smoothstep(48, 120, apart)) * reaches;
  const wall = (1 - std.smoothstep(26, 46, apart)) * reaches;
  const deep = std.max(height - floor, 0);
  const out = std.saturate((apart - 26) / (20 + deep * CANYONS.spread));
  const climbed = (std.floor(out * CANYONS.steps) + std.smoothstep(0.75, 1, std.fract(out * CANYONS.steps))) / CANYONS.steps;
  height = std.mix(height, std.min(height, floor + deep * climbed), reaches);

  const relief = (4 + 30 * core * core) * (1 - wall) * (1 - plateau * 0.8) * (1 - range.floor * 0.85);
  height += damped(q, spacing) * relief;

  let bed = d.f32(0);
  let boulder = d.f32(0);
  let shrub = d.u32(0);
  let spire = d.f32(0);
  const onFloor = wall * std.saturate(floor + 3 - height);
  if (onFloor > 0) {
    const across = line.x / std.max(std.length(gradient), 1 / 1500);
    const channel = std.abs(across - perlin.sample(q / 170 + 13.3) * 16);
    bed = (1 - std.smoothstep(2, 4.5 + spacing * 0.5, channel)) * onFloor;
    height -= bed * 1.5;

    const square = std.floor(p / BOULDER);
    randf.seed3(d.vec3f(square, 51.7));
    const radius = 1.3 + 1.6 * randf.sample();
    const centre = (square + 0.25 + d.vec2f(randf.sample(), randf.sample()) * 0.5) * BOULDER;
    const off = std.distance(p, centre) / radius;
    if (randf.sample() < 0.3 && off < 1) {
      boulder = std.saturate(onFloor * 2 - 1) * std.saturate((radius * 2) / spacing - 0.5);
      height += boulder * radius * 1.3 * std.sqrt(1 - off * off);
    }

    const spireSquare = std.floor(p / SPIRE);
    randf.seed3(d.vec3f(spireSquare, 63.1));
    const spireAt = (spireSquare + 0.3 + d.vec2f(randf.sample(), randf.sample()) * 0.4) * SPIRE;
    const width = 3 + 3 * randf.sample();
    const tall = 18 + 26 * randf.sample();
    const reach = std.distance(p, spireAt) / width;
    if (randf.sample() < 0.6 && reach < 1.5) {
      spire = std.smoothstep(1.5, 0.9, reach) * onFloor;
      height = std.max(
        height,
        strata(floor + tall * std.mix(0.12, 1, std.smoothstep(1.5, 0.95, reach)), d.f32(3)) * spire + height * (1 - spire),
      );
    }

    const shrubSquare = std.floor(xz / SHRUB);
    randf.seed3(d.vec3f(shrubSquare, 77.9));
    const shrubAt = shrubSquare * SHRUB + 1 + std.floor(d.vec2f(randf.sample(), randf.sample()) * 2.99);
    const plus = std.abs(std.floor(xz) - shrubAt);
    if (spacing < 2 && randf.sample() < 0.35 && plus.x + plus.y <= 1 && onFloor > 0.7 && bed < 0.3) {
      shrub = std.select(d.u32(Kind.rust), Kind.fir, randf.sample() < 0.6);
    }
  }

  let ash = d.f32(0);
  let mesa = d.f32(0);
  const volcanoCell = std.floor(p / VOLCANO_CELL);
  for (let n = 0; n < 9; n++) {
    const volcano = volcanoOf(volcanoCell + d.vec2f(d.f32(n % 3) - 1, d.f32(std.intdiv(n, 3)) - 1));
    const tall = volcano.w;
    const off = std.distance(p, volcano.xy) / volcano.z;
    if (tall > 0 && off < 1) {
      const rim = tall * std.pow(0.8, 1.4);
      let cone = tall * std.pow(1 - off, 1.4);
      if (off < 0.2) cone = std.mix(rim - 75, rim, std.smoothstep(0.09, 0.2, off));
      height = std.max(height, SEA - 6 + cone + perlin.sample(q / 30) * 3 * (1 - off));
      ash = std.max(ash, std.smoothstep(0.75, 0.55, off));
    }
  }
  const featureCell = std.floor(p / FEATURE_CELL);
  let vent = d.f32(BASALT.reach);
  for (let n = 0; n < 9; n++) {
    const cell = featureCell + d.vec2f(d.f32(n % 3) - 1, d.f32(std.intdiv(n, 3)) - 1);
    randf.seed3(d.vec3f(cell, 29.7));
    const centre = (cell + 0.3 + d.vec2f(randf.sample(), randf.sample()) * 0.4) * FEATURE_CELL;
    const roll = randf.sample();
    const radius = 70 + 70 * randf.sample();
    const top = SEA + 64 + 48 * randf.sample();
    const off = std.distance(p, centre) / radius;
    if (roll >= 0.22 && roll < 0.7 && country.w > 0.05) vent = std.min(vent, off);
    if (roll < 0.22 && off < 1.6) {
      const cliff = std.smoothstep(1, 0.9, off);
      const skirt = std.smoothstep(1.6, 1, off) * 0.3;
      height = std.max(height, strata(std.mix(height, top, std.max(cliff, skirt)), d.f32(6)));
      mesa = std.max(mesa, std.smoothstep(1.2, 0.95, off));
    } else if (roll < 0.7 && off < 1 && country.w > 0.05) {
      const tall = radius * 0.5 * country.w;
      const cone = tall * std.pow(1 - off, 1.3) - std.smoothstep(0.3, 0.12, off) * tall * 0.35;
      height += cone;
      ash = std.max(ash, std.smoothstep(0.95, 0.7, off) * std.step(0.5, country.w));
    } else if (roll > 0.7 && off < 2.4 && height < SEA - 1) {
      const isle = perlin.sample(q / 58 + cell * 7.1) + 0.3 * (1 - off / 2.4) - 0.12;
      const raised = SEA + 5 + 9 * std.saturate(isle * 4);
      height = std.mix(height, raised, std.smoothstep(0.0, 0.05, isle));
    }
  }
  height = std.clamp(height, 2, CEILING - 14);

  // Shape the tarn last to keep later height changes out of its bed
  const tarn = tarnAt(p);
  let pond = d.f32(0);
  if (tarn.w > 0) {
    const off = std.distance(p, tarn.xy) / tarn.z;
    height = std.max(height, std.mix(tarn.w + 1, height, std.smoothstep(std.max(1.05, 1 + 1 / tarn.z), BANK, off)));
    if (off < 1) {
      height = std.min(height, tarn.w - 0.5 - 4 * (1 - off * off) + perlin.sample(q / 9) * 0.6);
      pond = tarn.w - std.floor(height);
    }
  }

  const bare = height > ALPINE.bare + patchy * 70;
  const red =
    (risen > CLAY.stands + patchy * CLAY.feather && height > SEA + 14) || (wall + shoulder * 0.6) * (0.4 + dry) > 0.3 || mesa > 0.5;
  let kind = d.u32(Kind.grass);
  if (height < SEA + 1.6 + patchy * 1.5) kind = Kind.sand;
  if (height < SEA - 7) kind = Kind.soil;
  if (red) kind = Kind.clay;
  // Canyon walls retain their red strata through a range
  if (bare && wall + shoulder * 0.6 < 0.5) kind = Kind.stone;
  if (wall > 0.5 && height < floor + 2) kind = std.select(d.u32(Kind.grass), Kind.sand, dry > 0.2);
  if (bed > 0.5) kind = std.select(d.u32(Kind.sand), Kind.stone, perlin.sample(p / 3.1) > 0.35);
  if (boulder > 0.3) kind = Kind.stone;
  if (spire > 0.5) kind = Kind.clay;
  if (shrub !== 0 && pond === 0) {
    height += 1;
    kind = shrub;
  }
  if (ash > 0.5 && height > SEA + 3) kind = Kind.ash;
  const reach = (1 - std.smoothstep(1, BASALT.reach, vent)) * std.saturate(country.w * inland * (1 - table) * (1 - range.foot) * 2);
  if (kind === Kind.grass && reach > 0) {
    const over = low.x - (SEA - 10 + inland * 12) + inland * knoll * 4;
    const pocket = perlin.sample(q / 31 + 6.6);
    if (pocket < BASALT.pockets && over + pocket * BASALT.broken < BASALT.level * reach + patchy * BASALT.feather) kind = Kind.basalt;
  }
  if (pond > 0) kind = Kind.sand;

  const mountain = std.smoothstep(0.02, 0.2, range.foot);
  const woods = std.max(std.max(std.smoothstep(-0.05, 0.3, perlin.sample(q / 260 + 71.3)), mountain * 0.85), country.y);
  const clumps = perlin.sample(q / 47 + 15.4) * 0.5 + 0.5;
  const valley = std.max(std.max(1 - std.smoothstep(SEA + 20, SEA + 90, height), mountain * 0.8), country.y) * (1 - dry * 0.92);
  const treeline = std.mix(
    1 - std.smoothstep(130, 170, height),
    1 - std.smoothstep(ALPINE.treeline - 200, ALPINE.treeline, height + patchy * 40),
    mountain,
  );
  const climbing = std.mix(
    (height - 90) / 80,
    std.smoothstep(ALPINE.treeline - 100, ALPINE.treeline + 250, height) * 0.75 - 0.25,
    mountain,
  );
  const parched = std.saturate(dry * 0.8 + climbing + patchy * 0.3);
  const forest =
    (0.02 + woods * (0.65 + clumps * 0.35) * valley) *
    treeline *
    std.select(d.f32(1), 0, pond > 0) *
    std.select(d.f32(1), BASALT.wooded, kind === Kind.basalt);

  let litter = d.vec2f();
  if (kind === Kind.grass) {
    litter = floorOf(p, forest, parched, spacing);
    if (litter.x >= 0.5) kind = std.select(d.u32(Kind.podzol), Kind.moss, litter.y >= 0.5);
  }
  return Ground({
    height: std.floor(height),
    kind,
    dry: parched,
    forest,
    pond,
    lakes: country.z,
    warm: std.max(country.x, country.z),
    floor: litter,
  });
});
