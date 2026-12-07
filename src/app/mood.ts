import { bloom, tone, type Bloom, type Exposure } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import * as skyOf from '../render/sky.ts';
import type { Blocks } from '../world/blocks.ts';
import { glassy, Kind, woody } from '../world/cells.ts';

/** Canopy probe around the eye every `every` frames; under a closed canopy exposure keys to `key` */
const CANOPY = { reach: 6, step: 3, height: 32, every: 6, key: 0.4 } as const;
/**
 * Night uses a fixed exposure so moonlit land keeps one brightness. From dusk the bloom threshold
 * drops to `threshold` so lamp cores spill but the walls they light do not
 */
const NIGHT = { exposure: 3, threshold: 0.5 } as const;
/**
 * Daytime adapted range. After sunset the ceiling lifts up to `DUSK_LIFT` times over the `LIFTS`
 * sun heights so the picture dims gradually instead of all at once when it meets the ceiling
 */
export const DAY_EXPOSURE = { lowest: 0.05, highest: 24 } as const;
const DUSK_LIFT = 4;
const LIFTS = [0.02, -0.06] as const;

const MOSS = d.vec3f(0.82, 1.08, 1.02);
const WARM = d.vec3f(1.08, 1, 0.86);
/**
 * Scotopic shift: at night the darkest tones lose colour towards this blue, fully below
 * `MOONLIT_DIM[0]` and not at all above `MOONLIT_DIM[1]`. Lamplit and sky pixels keep their hue
 */
const MOONLIT = d.vec3f(0.55, 0.92, 2.2);
const MOONLIT_DIM = [0.008, 0.05] as const;
const MOONLIT_LOSS = 0.5;

/** Karis-style weighting keeps a single hot texel from blooming into a blot */
export const glowing = (color: d.v3f) => {
  'use gpu';
  return bloom.threshold(color / (1 + std.max(color.x, std.max(color.y, color.z)) / 256));
};

/** Post-tone grade: gentle S-curve, mossy shadows, warmer highlights, and warm lights kept saturated */
export const grade = (color: d.v3f, _uv: d.v2f, night: number) => {
  'use gpu';
  const encoded = std.sqrt(std.saturate(color));
  const curved = std.mix(encoded, encoded * encoded * (3 - 2 * encoded), 0.22);
  let graded = curved * curved;
  const grey = tone.luminance(graded);
  const light = std.smoothstep(0.25, 0.85, grey);
  const warm = std.saturate((graded.x - graded.z) * 3);
  graded = std.max(std.mix(d.vec3f(grey), graded, 0.97 + 0.35 * light * warm), d.vec3f());
  const shade = 1 - std.smoothstep(0.02, 0.3, grey);
  const lamplit = std.saturate(((graded.x - graded.z) / std.max(std.max(graded.x, graded.z), 1e-4) + 0.3) * 3);
  const bluer = std.saturate((graded.z / std.max(graded.y, 1e-4) - 1.5) * 2);
  const moonlit = night * MOONLIT_LOSS * (1 - std.smoothstep(MOONLIT_DIM[0], MOONLIT_DIM[1], grey));
  graded = std.mix(graded, MOONLIT * grey, moonlit * (1 - std.max(lamplit, bluer)));
  return graded * std.mix(d.vec3f(1), MOSS, shade * 0.35 * (1 - night)) * std.mix(d.vec3f(1), WARM, light * 0.6);
};

/** Deep caves cap the exposure ceiling while shallow alcoves transition smoothly */
const exposureRange = (night: number, lift: number, cave: number) => {
  const dayHigh = DAY_EXPOSURE.highest * DUSK_LIFT ** lift;
  const highest = dayHigh + (NIGHT.exposure - dayHigh) * night;
  const deep = Math.max(0, Math.min(1, (cave - 0.35) / 0.58));
  const smoothDeep = deep * deep * (3 - 2 * deep);
  const caveGoal = 1.85 + (NIGHT.exposure - 1.85) * night;
  const caveCap = caveGoal + (highest - caveGoal) * (1 - smoothDeep) ** 2;
  return {
    lowest: DAY_EXPOSURE.lowest + (NIGHT.exposure - DAY_EXPOSURE.lowest) * night,
    highest: Math.min(highest, caveCap),
  };
};

/**
 * Keys exposure, bloom threshold and the night grade to the hour and to what hides the sky over
 * the eye: foliage (`shaded`) and rock (`caved`)
 */
export function create(root: TgpuRoot, blocks: Blocks, glow: Bloom, adapted: Exposure) {
  const night = root.createUniform(d.f32);
  // Inputs last applied, to skip redundant patches
  let keyed = -1;
  let keyedLift = -1;
  let thresholdFor = -1;
  let shaded = 0;
  let keyedShade = 0;
  let caved = 0;
  let keyedCave = 0;
  let canopyIn = 0;
  /** Matched shots hold the exposure fixed */
  let exposureHeld = false;

  const coverOver = (at: readonly number[]) => {
    let leaves = 0;
    let rock = 0;
    const x = Math.floor(at[0]!);
    const y = Math.floor(at[1]!);
    const z = Math.floor(at[2]!);
    for (let dx = -CANOPY.reach; dx <= CANOPY.reach; dx += CANOPY.step) {
      for (let dz = -CANOPY.reach; dz <= CANOPY.reach; dz += CANOPY.step) {
        const cx = x + dx;
        const cz = z + dz;
        const roof = blocks.roof(cx, cz);
        if (roof !== undefined && roof <= y + 1) continue;
        let sawLeaf = false;
        let sawRock = false;
        for (let up = 1; up <= CANOPY.height; up++) {
          const kind = blocks.get(cx, y + up, cz);
          if (kind === Kind.air) continue;
          if (woody(kind)) sawLeaf = true;
          else if (kind !== Kind.lamp && !glassy(kind)) {
            sawRock = true;
            break;
          }
        }
        if (sawRock) rock++;
        else if (sawLeaf) leaves++;
      }
    }
    const side = (2 * CANOPY.reach) / CANOPY.step + 1;
    const total = side * side;
    shaded = leaves / total;
    caved = rock / total;
  };

  return {
    /** Night share for `grade` */
    night,

    update(eye: readonly number[], day: { readonly night: number; readonly hour: number }) {
      if (--canopyIn <= 0) {
        canopyIn = CANOPY.every;
        coverOver(eye);
      }
      const dusk = Math.min(1, Math.max(0, (0.1 - skyOf.sunHeightAt(day.hour)) / 0.16));
      if (Math.abs(dusk - thresholdFor) > 0.01) {
        thresholdFor = dusk;
        glow.settings.patch({ threshold: 1 + (NIGHT.threshold - 1) * dusk });
      }
      const lift = Math.min(1, Math.max(0, (LIFTS[0] - skyOf.sunHeightAt(day.hour)) / (LIFTS[0] - LIFTS[1])));
      const dark = day.night;
      if (Math.abs(dark - keyed) > 0.01 || Math.abs(lift - keyedLift) > 0.01 || shaded !== keyedShade || caved !== keyedCave) {
        keyed = dark;
        keyedLift = lift;
        keyedShade = shaded;
        keyedCave = caved;
        // By day, canopies and deep caves lower the key while shallow alcoves stay readable
        const deepCave = Math.max(0, Math.min(1, (keyedCave - 0.35) / 0.58));
        const under = 1 - (1 - CANOPY.key) * Math.min(1, shaded + deepCave * 1.1) * (1 - keyed);
        adapted.settings.patch({ key: (0.18 - 0.15 * keyed) * under, ...(exposureHeld ? {} : exposureRange(keyed, keyedLift, keyedCave)) });
        night.write(keyed);
      }
    },

    /** Holds exposure for matched shots; `undefined` adapts again */
    expose(value: number | undefined) {
      exposureHeld = value !== undefined;
      adapted.settings.patch(value === undefined ? exposureRange(keyed, keyedLift, keyedCave) : { lowest: value, highest: value });
    },
  };
}
