import { shading } from '@typegpu/kit';
import { perlin2d, randf } from '@typegpu/noise';
import { d, std } from 'typegpu';
import { Kind, SEA } from '../../world/cells.ts';
import { ALPINE, alpineToneOf, bareSlopeAt, colorOf, FLOOR, GULLIES, kept, Look, SNOW, snowLineAt, standColorOf, standsAt, STEEP, STRATA, stratumOf } from '../../world/land.ts';

/** Loose grey-brown rock under the bare heights. */
const SCREE = d.vec3f(0.17, 0.15, 0.12);
/** How much of burnt ground its bare trunks and their shadows darken from afar, where they stand thickest. */
const TRUNKS = 0.8;
/**
 * The far land's relief in cells: its slow roll, patches at two finer scales on its slopes, and
 * the strata's ledges on its steep faces, as a share of a band; and how far each stratum's tone
 * strays from the rock's. Each is fixed in the world and the same from every side.
 */
const RELIEF = { roll: 10, patches: 5, grain: 2, ledges: 0.12, tones: 0.12 } as const;
/**
 * Woods far off: their crowns' size, their groves', their stands', how far their edge wanders, how high they
 * stand over the meadow and how much a crown bulges; conifers take over from broadleaf between
 * the heights `conifers` gives.
 */
const CANOPY = { crown: 7, grove: 26, stand: 110, ragged: 60, tall: 3, bulge: 1.5, conifers: [SEA + 140, SEA + 420] } as const;
/**
 * Woods on the coarse maps from region `CROWNS.from` out, the width-16 map's, stand as block
 * crowns half a map cell across over their meadow and the tops of their raised columns: clumped
 * in groves, each `CROWNS.rise` of its width a step up to `CROWNS.steps` steps, with gaps to the
 * floor. A pixel marches its ray through them up to `CROWNS.march` crowns, so a crown shows its
 * wall towards the eye, and each is shaded by the crown towards the sun.
 */
export const CROWNS = { from: 5, rise: 0.375, steps: 3, march: 8 } as const;
/** The far land's colour and how far out of its surface it stands, its relief. */
const FarLand = d.struct({ color: d.vec3f, relief: d.f32 });
/** Where a pixel's ray meets the far crowns: its point, over the face, the way it faces, the crown's step and place. */
const Crown = d.struct({ at: d.vec3f, normal: d.vec3f, step: d.f32, cell: d.vec2f });

/**
 * A gully kernel's weight falls with its squared distance `d²`, in wavelengths, as
 * `(1 - KERNEL * d²)³`: close to `gulliesAt`'s `exp(-3 * d²)`, and nothing past 1.27 wavelengths,
 * so a kernel that far off is never worked out.
 */
const KERNEL = 0.62;

/** Noise at a place, weighted by how much of it survives the pixel, and not sampled where none does. */
const keptNoise = (at: d.v2f, weight: number) => {
  'use gpu';
  if (weight <= 0) return d.f32(0);
  return perlin2d.sample(at) * weight;
};

/**
 * The gullies' height at `q`, from -1 to 1, as `gulliesAt(q, wavelength, across).x` gives it with
 * its kernel compact, for the far land's shading alone: the same jittered kernels, without their
 * gradient, each worked out only where it reaches.
 */
const gullyReliefAt = (q: d.v2f, wavelength: number, across: d.v2f) => {
  'use gpu';
  const p = q / wavelength;
  const home = std.floor(p);
  let sum = d.f32(0);
  let weights = d.f32(0);
  for (let n = 0; n < 9; n++) {
    const cell = home + d.vec2f(d.f32(n % 3) - 1, d.f32(std.intdiv(n, 3)) - 1);
    randf.seed3(d.vec3f(cell, wavelength));
    const to = p - cell - d.vec2f(randf.sample(), randf.sample());
    const near = std.max(1 - std.dot(to, to) * KERNEL, 0);
    if (near > 0) {
      const weight = near * near * near;
      sum += std.cos(std.dot(to, across) * 2 * Math.PI) * weight;
      weights += weight;
    }
  }
  return sum / std.max(weights, 1e-6);
};

/**
 * The far land at a pixel, from its own height and the slope of the land's edgeless look
 * rather than from its cell, so zones break along the land and not along the cells: patches
 * over its slopes and ledges across its faces, scree under the bare heights, rock where it
 * stands steep and snow over the line on slopes it holds to. Colour greys with distance.
 * Every pattern lies fixed in the world, round rather than turned to the slope, and fades
 * before it is finer than a few pixels: `footprint` is the cells a pixel spans, `climb` how far
 * the height changes across one, `away` its reach and `cell` its level's spacing. The gullies
 * finer than the level's cells, which its heights leave out, cut its slopes here instead.
 * `strata` is how much the strata stand out as ledges: a block's wall that stays a wall already
 * stands for them.
 */
export const farLandOf = (look: d.Infer<typeof Look>, kind: number, dry: number, at: d.v3f, footprint: number, climb: number, away: number, cell: number, canopyChange: number, strata: number) => {
  'use gpu';
  const normal = look.normal;
  const flat = std.max(normal.y, 0.05);
  const slope = std.length(normal.xz) / flat;
  const sunward = std.clamp((2 * normal.z) / flat, -1, 1);
  const steep = std.smoothstep(0.25, 1.2, slope);
  const blur = footprint * 3;
  const roll = keptNoise(at.xz / 150 + 5.3, kept(150, blur));
  const patches = keptNoise(at.xz / 45 + 2.1, kept(45, blur));
  const grain = keptNoise(at.xz / 16 + 9.1, kept(16, blur));
  // Strata of uneven thickness, each a ledge under a cliff over its top and its own tone, fading
  // before a band is thinner than a few pixels; a cliff's edge widens to the height eight pixels
  // climb, so from afar it shades softly rather than as a dark line
  const holding = bareSlopeAt(at.y);
  const bare = std.max(std.smoothstep(0.3, 0.6, (look.rock * STEEP) / holding + grain * 0.1), std.smoothstep(holding * 0.75, holding * 1.1, slope + grain * 0.2));
  const scree = std.smoothstep(ALPINE.bare - 200, ALPINE.bare - 80, at.y + roll * 60) * std.smoothstep(STEEP * SNOW.scree * 0.7, STEEP * SNOW.scree, slope);
  let color = std.mix(look.color, SCREE, scree);
  // Each part below is worked out only where it can show: strata on rock, snow near its line,
  // crowns where woods grow
  let ledge = d.f32(0);
  if (bare > 0) {
    const tread = stratumOf(at.y, at.xz);
    const banded = kept(STRATA.band, climb * 3) * bare;
    const through = std.fract(tread);
    ledge = (std.smoothstep(1 - std.max(0.2, (climb * 8) / STRATA.band), 1, through) - through) * STRATA.band * RELIEF.ledges * banded * strata;
    randf.seed2(d.vec2f(std.floor(tread), 9.3));
    const tone = (randf.sample() - 0.5) * 2 * RELIEF.tones;
    const stone = colorOf(Kind.stone) * alpineToneOf(at.y, tread, climb * 3) * (1 + tone * banded);
    color = std.mix(color, std.select(stone, colorOf(kind), kind === Kind.clay || kind === Kind.ash), bare);
  }
  let snow = d.f32(0);
  if (at.y > SNOW.line - SNOW.aspect - SNOW.ragged - 50) {
    const line = snowLineAt(at.xz, sunward) + 30 * patches;
    const holds = STEEP * SNOW.holds;
    snow = std.smoothstep(line - 10, line + 10, at.y) * (1 - std.smoothstep(holds * 0.8, holds * 1.25, slope + grain * 0.15));
    color = std.mix(color, colorOf(Kind.snow), snow);
  }
  // Woods: crowns a few cells across, lit tops over dark gaps, inside an edge cut per pixel
  // against the land's cover, ragged and fixed in the world, standing a few cells over the
  // meadow so the edge catches the light
  let woods = d.f32(0);
  // Burnt ground's bare trunks, thinner than a pixel from afar, darken it as they and their
  // shadows do near, over the share of it they stand on; soil lies bare only where land burnt or under water
  if (kind === Kind.ash || kind === Kind.soil) color = color * (1 - TRUNKS * look.canopy * std.smoothstep(0.3, 1, footprint));
  else if (look.canopy > 0.04 && bare < 1 && snow < 1) {
    const crowns = keptNoise(at.xz / CANOPY.crown + 4.4, kept(CANOPY.crown, blur));
    const groves = keptNoise(at.xz / CANOPY.grove + 3.3, kept(CANOPY.grove, blur));
    const ragged = keptNoise(at.xz / CANOPY.ragged + 7.2, kept(CANOPY.ragged, blur));
    const cover = std.saturate(look.canopy * 1.6) + 0.3 * ragged + 0.15 * groves + 0.12 * crowns - 0.38;
    // The edge spans what the cover changes across the pixel: the canopy's own change, measured,
    // and each pattern's steepest
    const edge =
      0.005 + 1.6 * canopyChange +
      footprint * (((2 * Math.PI * 0.3) / CANOPY.ragged) * kept(CANOPY.ragged, blur) + ((2 * Math.PI * 0.15) / CANOPY.grove) * kept(CANOPY.grove, blur) + ((2 * Math.PI * 0.12) / CANOPY.crown) * kept(CANOPY.crown, blur));
    const wooded = std.smoothstep(-edge, edge, cover) * (1 - bare) * (1 - snow);
    // Stands of conifer and broadleaf, darker and lighter, with conifers taking over up the slopes
    const stands = keptNoise(at.xz / CANOPY.stand + 8.8, kept(CANOPY.stand, blur));
    const broadleaf = std.saturate(patches + 0.5 + 1.2 * stands - 1.3 * std.smoothstep(CANOPY.conifers[0], CANOPY.conifers[1], at.y + roll * 60));
    let leaves = std.mix(colorOf(Kind.fir), colorOf(Kind.leaf), broadleaf) * (0.85 + 0.4 * stands) * (0.75 + 0.5 * crowns) * (0.65 + 0.75 * groves - 0.35 * std.smoothstep(-0.15, -0.5, groves));
    // The far woods take the stands' colours the crowns nearer take
    const stand = standsAt(at.xz, blur);
    leaves = standColorOf(leaves, stand, std.max(broadleaf, stand.x));
    color = std.mix(color, leaves, wooded);
    woods = wooded * (CANOPY.tall + (crowns + 3 * groves) * CANOPY.bulge);
  }
  // Past a few kilometres every hue fades towards grey before the haze lies over it, so it
  // mutes rather than turns pastel; red rock fades soonest
  const red = std.saturate((color.x - color.y) * 6 - 0.2);
  const grey = d.vec3f(std.dot(color, d.vec3f(0.3, 0.55, 0.15))) * d.vec3f(1.05, 1, 0.94);
  color = std.mix(color, grey, std.max(red * std.smoothstep(1500, 6000, away) * 0.7, std.smoothstep(4000, 12000, away) * 0.6));
  const fall = normal.xz / std.max(std.length(normal.xz), 1e-4);
  // Gullies cut hard into rock, the heights and dry country; on low and wooded hills only the
  // broadest show, faintly. A bump turns with its slope, so each fades while it is still eight
  // pixels long
  let gullies = d.f32(0);
  if (slope > 0.03) {
    const hard = std.max(std.max(bare, std.smoothstep(ALPINE.treeline - 300, ALPINE.treeline, at.y)), dry * 0.8) * (1 - 0.5 * std.saturate(look.canopy * 2));
    let wavelength = d.f32(GULLIES.longest);
    for (let octave = 0; octave < GULLIES.octaves; octave++) {
      const shown = kept(wavelength, footprint * 8) * (1 - kept(wavelength, cell)) * std.select(hard, d.f32(1), octave < 2);
      if (shown > 0) gullies += gullyReliefAt(at.xz, wavelength, d.vec2f(-fall.y, fall.x)) * wavelength * shown;
      wavelength *= 0.5;
    }
    gullies *= std.mix(GULLIES.soft, 1, hard);
  }
  const relief =
    roll * RELIEF.roll + (patches * RELIEF.patches + grain * RELIEF.grain) * steep + ledge + woods +
    (gullies * GULLIES.relief * std.smoothstep(0.03, 0.3, slope)) / (1 + GULLIES.damped * slope * slope);
  return FarLand({ color, relief });
};

/** A far crown's step over the land, 0 in its gaps, by its place `q` among crowns `size` wide, in woods `canopy` covers. */
const crownStepOf = (q: d.v2f, size: number, canopy: number) => {
  'use gpu';
  const c = (q + 0.5) * size;
  randf.seed2(c * 0.731 + 0.17);
  const own = randf.sample();
  randf.seed2(std.floor((c + size * 1.5) / (size * 4)) + 41.7);
  const grove = randf.sample();
  randf.seed2(std.floor(c / (size * 2)) + 13.1);
  const clump = randf.sample();
  const cover = std.saturate(canopy * 1.6) + 0.3 * (grove * 2 - 1) + 0.2 * (clump * 2 - 1) + 0.12 * (own * 2 - 1) - 0.38;
  return std.select(d.f32(0), 1 + std.floor(std.saturate(0.15 + 0.5 * clump + 0.45 * own) * (CROWNS.steps - 0.001)), cover > 0);
};
/**
 * The far crown a pixel's ray meets on its way to the face at `at`, from where the ray stands
 * as high as the tallest crown, or `CROWNS.march` crowns back, crossing one crown at a time.
 */
const crownMet = (at: d.v3f, toEye: d.v3f, size: number, canopy: number) => {
  'use gpu';
  const level = std.max(std.length(toEye.xz), 1e-4);
  const k = toEye.y / level;
  const way = std.neg(toEye.xz) / level;
  const dir = std.select(way, d.vec2f(1e-5), std.lt(std.abs(way), d.vec2f(1e-5)));
  const rise = size * CROWNS.rise;
  const total = std.min((rise * CROWNS.steps) / std.max(k, 1e-3), size * (CROWNS.march - 0.5));
  const start = at.xz - dir * total;
  const g = start / size;
  let cell = std.floor(g);
  const step = std.sign(dir);
  const delta = std.abs(1 / dir);
  let tMax = (cell + std.max(step, d.vec2f()) - g) / dir;
  const end = total / size;
  let t = d.f32(0);
  let crossed = d.vec2f();
  let met = Crown({ at: d.vec3f(at.x, 0, at.z), normal: d.vec3f(0, 1, 0), step: 0, cell: std.floor(at.xz / size) });
  for (let i = 0; i < CROWNS.march; i++) {
    const out = std.min(std.min(tMax.x, tMax.y), end);
    const h = crownStepOf(cell, size, canopy);
    const top = h * rise;
    const into = (total - t * size) * k;
    if (h > 0 && i > 0 && into <= top) {
      const point = start + dir * (t * size);
      met = Crown({ at: d.vec3f(point.x, into, point.y), normal: d.vec3f(-crossed.x, 0, -crossed.y), step: h, cell: d.vec2f(cell) });
      break;
    }
    if ((total - out * size) * k <= top) {
      const point = start + dir * std.max(total - top / std.max(k, 1e-3), t * size);
      met = Crown({ at: d.vec3f(point.x, top, point.y), normal: d.vec3f(0, 1, 0), step: h, cell: d.vec2f(cell) });
      break;
    }
    if (out >= end) break;
    if (tMax.x < tMax.y) {
      t = tMax.x;
      crossed = d.vec2f(step.x, 0);
      cell = cell + crossed;
      tMax = tMax + d.vec2f(delta.x, 0);
    } else {
      t = tMax.y;
      crossed = d.vec2f(0, step.y);
      cell = cell + crossed;
      tMax = tMax + d.vec2f(0, delta.y);
    }
  }
  return met;
};
/** How much of the sun the crown next towards it hides from the point `met` meets. */
const crownShadowOf = (met: d.Infer<typeof Crown>, size: number, canopy: number) => {
  'use gpu';
  const sun = shading.towardsSun();
  if (sun.y <= 0 || std.dot(met.normal, sun) <= 0) return d.f32(1);
  const across = std.abs(sun.x) > std.abs(sun.z);
  const along = std.select(sun.z, sun.x, across);
  const toward = std.select(d.vec2f(0, std.sign(sun.z)), d.vec2f(std.sign(sun.x), 0), across);
  const edge = (std.select(met.cell.y, met.cell.x, across) + std.select(d.f32(0), d.f32(1), along > 0)) * size;
  const gap = std.abs(edge - std.select(met.at.z, met.at.x, across));
  const over = crownStepOf(met.cell + toward, size, canopy) * size * CROWNS.rise;
  return std.select(d.f32(0), d.f32(1), over > met.at.y + (sun.y * gap) / std.max(std.abs(along), 1e-3));
};
/**
 * A far crown's part lit as `normal` faces, in the sun but for `shadow`, fogged at the face's point
 * `at`. A part wholly in shadow, which takes in every part facing away from the sun, has no sun to
 * reflect, so its shadow map is not read.
 */
const crownLit = (color: d.v3f, roughness: number, occlusion: number, at: d.v3f, normal: d.v3f, shadow: number) => {
  'use gpu';
  const material = shading.Material({ color, roughness, emission: d.vec3f(), metallic: 0, occlusion });
  const point = shading.pointAt(at, normal);
  let lit = shading.ambient.$(material, point);
  if (shadow < 1) {
    const air = shading.settings();
    const radiance = air.sunColor * (air.sunIntensity * shading.sunShare(point) * (1 - shadow));
    lit += shading.reflect.$(material, point, shading.towardsSun(), radiance);
  }
  const fogged = shading.fog.$(point);
  return std.min(lit * fogged.through + fogged.added, d.vec3f(65504));
};
/**
 * The far woods' block crowns `size` wide a pixel's ray towards the eye, `toEye`, meets over the
 * face at `at`, lit: woods `canopy` covers, or a raised column's own crown `crown` where it is a
 * `column`, over the meadow `ground`, each crown's tone its own and shaded by the next towards the sun.
 */
export const farCrownsLit = (at: d.v3f, toEye: d.v3f, size: number, canopy: number, column: boolean, crown: d.v3f, ground: d.v3f, roughness: number, occlusion: number) => {
  'use gpu';
  const met = crownMet(at, toEye, size, canopy);
  const c = (met.cell + 0.5) * size;
  randf.seed2(c * 0.731 + 0.17);
  const own = randf.sample();
  randf.seed2(std.floor((c + size * 1.5) / (size * 4)) + 41.7);
  const broad = std.saturate(randf.sample() * 1.6 - 0.3 - 1.3 * std.smoothstep(CANOPY.conifers[0], CANOPY.conifers[1], at.y));
  const leaves = std.select(std.mix(colorOf(Kind.fir), colorOf(Kind.leaf), broad), crown, column) * (0.8 + 0.35 * own) * (0.85 + 0.1 * met.step);
  const floor = std.select(std.mix(ground, FLOOR, 0.5 * std.saturate(canopy * 2)), leaves * 0.45, column);
  const wall = met.normal.y < 0.5;
  const tone = std.select(std.select(leaves, floor, met.step === 0), leaves * 0.9, wall);
  const shade = std.select(std.select(0.6 + 0.13 * met.step, std.mix(1, 0.45, std.saturate(canopy * 2)), met.step === 0), d.f32(0.55), wall) * occlusion;
  return crownLit(tone, roughness, shade, at, met.normal, crownShadowOf(met, size, canopy));
};
