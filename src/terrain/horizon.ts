import { type Frame } from '@typegpu/kit';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { PHONE } from '../app/reach.ts';
import { CEILING } from '../world/cells.ts';
import { heightOf, surfaceOf, wetOf } from '../world/land.ts';
import { bottomOf, topOf } from '../world/runs.ts';
import { HANDLES, LEVELS, octaveOf, SPAN, spacingOf, WATERS, type Terrain } from './terrain.ts';

const LOOK = 16000;
/** Grow the step with distance. Select the level by distance alone so scrolling cannot change the sampled casters */
const STRIDE = 0.025;
const COLUMNS = 34;
const STEPS = 450;

/** Refresh on elapsed frames or sun travel. The travel limit bounds shadow lag at faster day speeds */
const EVERY = PHONE ? 8 : 4;
const TRAVEL = PHONE ? 1.1e-3 : 5.6e-4;

/** Angular diameter in radians. A distant caster has a wider penumbra */
const DISC = 0.0093;
/** Under the highest local overhang, store one shadow bit per vertical slice */
const SLICE = 3;
const SLICES = 21;
const REACHES = 32;
/** Flag a floating band or local roof in the low packed top */
const HELD = 1 << 15;
/** Fractional caster heights keep edges moving smoothly as the sun turns */
const PARTS = 16;

const Aim = d.struct({
  /** Horizontal sun direction and ray rise per horizontal cell */
  way: d.vec2f,
  climb: d.f32,
  first: d.u32,
  /** Sample cached casters at the origins used when tracing them */
  origins: d.arrayOf(d.vec4i, LEVELS),
});

/**
 * Store all casters and distant-only casters separately. tops packs both heights in sixteenths of a cell.
 * A band packs its top, bottom and ray length in 11, 11 and 10 bits. Zero means no band.
 * roof packs the highest overhang's underside in 11 bits, then one occlusion bit per slice below it
 */
const Column = d.struct({
  tops: d.u32,
  all: d.f32,
  far: d.f32,
  roof: d.u32,
  allBand: d.u32,
  allAt: d.f32,
  farBand: d.u32,
  farAt: d.f32,
});
const Casters = d.arrayOf(Column, LEVELS * SPAN * SPAN);

/**
 * Trace toward the sun through the clipmap. Caching caster height and distance lets the shadow
 * follow the sun's elevation between traces
 */
export function create(root: TgpuRoot, terrain: Terrain, near: number) {
  const casters = root.createBuffer(Casters).$usage('storage');
  const aim = root.createUniform(Aim);
  const map = terrain.maps.as('readonly');
  const written = casters.as('mutable');
  const read = casters.as('readonly');

  const cellOf = (level: number, xz: d.v2f) => {
    'use gpu';
    return d.vec2i(std.floor((xz - d.vec2f(terrain.where.$.levels[level].xy)) / spacingOf(level)));
  };
  const inside = (cell: d.v2i) => {
    'use gpu';
    return cell.x >= 0 && cell.y >= 0 && cell.x < SPAN && cell.y < SPAN;
  };
  const indexOf = (level: number, cell: d.v2i) => {
    'use gpu';
    return d.u32((level * SPAN + cell.y) * SPAN + cell.x);
  };

  const groundOf = (index: number) => {
    'use gpu';
    const block = map.$[HANDLES + index];
    return std.select(d.f32(heightOf(map.$[index])), d.f32(topOf(map.$[block + 1])), block !== 0);
  };
  /** Interpolate between column centres so gentle slopes cast a continuous shadow */
  const groundAt = (level: number, at: d.v2f) => {
    'use gpu';
    const corner = (at - d.vec2f(terrain.where.$.levels[level].xy)) / spacingOf(level) - 0.5;
    const base = d.vec2i(std.floor(corner));
    const blend = std.fract(corner);
    const low = d.vec2i();
    const high = d.vec2i(SPAN - 1);
    const near = groundOf(indexOf(level, std.clamp(base, low, high)));
    const across = groundOf(indexOf(level, std.clamp(base + d.vec2i(1, 0), low, high)));
    const ahead = groundOf(indexOf(level, std.clamp(base + d.vec2i(0, 1), low, high)));
    const far = groundOf(indexOf(level, std.clamp(base + 1, low, high)));
    return std.mix(std.mix(near, across, blend.x), std.mix(ahead, far, blend.x), blend.y);
  };

  const trace = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [8, 8],
      in: { id: d.builtin.globalInvocationId },
    })(({ id }) => {
      'use gpu';
      const reach = d.f32(near);
      const traced = aim.$.first + id.z;
      const level = d.i32(traced);
      const spacing = spacingOf(traced);
      const from = d.vec2f(aim.$.origins[level].xy) + (d.vec2f(id.xy) + 0.5) * spacing;
      const climb = std.max(aim.$.climb, 0.004);
      const own = indexOf(level, d.vec2i(id.xy));
      const word = map.$[WATERS + own];
      const ground = d.f32(heightOf(map.$[own]));
      const shown = std.select(ground, std.max(ground, surfaceOf(word)), wetOf(word)) + spacing * 0.5;
      const listed = map.$[HANDLES + own];
      let roof = d.u32(0);
      if (listed !== 0) {
        const count = map.$[listed] & 0xffff;
        if (count > 1) {
          const highest = d.f32(bottomOf(map.$[listed + count]));
          let shaded = d.u32(0);
          for (let i = d.u32(2); i <= count; i++) {
            const bottom = d.f32(bottomOf(map.$[listed + i]));
            const top = d.f32(topOf(map.$[listed + i]));
            // Limit the local overhang's reach along the ray to REACHES columns
            let overhang = spacing * 0.5;
            for (let k = 1; k <= REACHES; k++) {
              const cell = cellOf(level, from + aim.$.way * (d.f32(k) * spacing));
              if (!inside(cell)) break;
              const there = indexOf(level, cell);
              const block = map.$[HANDLES + there];
              let meets = d.f32(heightOf(map.$[there])) > bottom;
              if (block !== 0) {
                meets = false;
                const runs = map.$[block] & 0xffff;
                for (let j = d.u32(1); j <= runs; j++) {
                  const run = map.$[block + j];
                  if (d.f32(bottomOf(run)) < top && d.f32(topOf(run)) > bottom) meets = true;
                }
              }
              if (!meets) break;
              overhang = (d.f32(k) + 0.5) * spacing;
            }
            for (let slice = d.u32(0); slice < SLICES; slice++) {
              const height = highest - SLICE * (d.f32(slice) + 0.5);
              if (height < bottom && bottom - height <= overhang * climb) shaded |= d.u32(1) << slice;
            }
          }
          roof = d.u32(highest) | (shaded << 11);
        }
      }
      let all = d.vec2f(-1e4, 0);
      let far = d.vec2f(-1e4, 0);
      let allBand = d.u32(0);
      let allAt = d.f32(0);
      let allFit = d.f32(-1e9);
      let farBand = d.u32(0);
      let farAt = d.f32(0);
      let farFit = d.f32(-1e9);
      let last = d.vec3f(0, 0, -1);
      let reading = level;
      let along = spacing;
      for (let n = 0; n < STEPS; n++) {
        const at = from + aim.$.way * along;
        reading = std.max(reading, std.min(LEVELS - 1, d.i32(std.ceil(std.log2(along / COLUMNS)))));
        let cell = cellOf(reading, at);
        while (!inside(cell) && reading < LEVELS - 1) {
          reading += 1;
          cell = cellOf(reading, at);
        }
        if (!inside(cell) || along > LOOK) break;
        const index = indexOf(reading, cell);
        const step = std.max(spacingOf(reading), along * STRIDE);
        const block = map.$[HANDLES + index];

        const land = groundAt(reading, at);
        // Remember the winning interval and its entry distance across steps
        let crossed = d.vec3f(0, 0, -1);
        if (block !== 0) {
          const count = map.$[block] & 0xffff;
          let best = d.f32(-1e9);
          for (let i = d.u32(2); i <= count; i++) {
            const run = map.$[block + i];
            const bottom = d.f32(bottomOf(run));
            const top = d.f32(topOf(run));
            // Overlapping runs continue the same overhang, so retain its entry distance
            const start = std.select(along, last.z, last.z >= 0 && bottom <= last.y && top >= last.x);
            const fit = std.min(shown - (bottom - (along + step) * climb), top - start * climb - shown);
            const band = d.u32(top) | (d.u32(bottom) << 11) | (d.u32(std.min(std.ceil(along + step - start), 1023)) << 22);
            if (fit > best) {
              best = fit;
              crossed = d.vec3f(bottom, top, start);
            }
            if (fit > allFit) {
              allFit = fit;
              allBand = band;
              allAt = start;
            }
            if (along >= reach && fit > farFit) {
              farFit = fit;
              farBand = band;
              farAt = start;
            }
          }
        }
        last = std.copy(crossed);
        const shade = land - along * climb;
        if (shade > all.x - all.y * climb) all = d.vec2f(land, along);
        if (along >= reach && shade > far.x - far.y * climb) far = d.vec2f(land, along);
        // Stop once even a caster at the world ceiling could not exceed the distant shadow
        if (along >= reach && CEILING - along * climb < far.x - far.y * climb) break;
        along += step;
      }
      written.$[own] = Column({
        tops:
          d.u32(std.min(std.max(all.x, 0) * PARTS, HELD - 1)) |
          (d.u32(std.min(std.max(far.x, 0) * PARTS, 0xffff)) << 16) |
          std.select(d.u32(0), HELD, (allBand | farBand | roof) !== 0),
        all: all.y,
        far: far.y,
        roof,
        allBand,
        allAt,
        farBand,
        farAt,
      });
    }),
  });

  /** Project the band's far lower edge and near upper edge onto the sample column */
  const coverOf = (band: number, at: number, height: number, climb: number, spacing: number) => {
    'use gpu';
    if (band === 0) return d.f32(0);
    const soft = at * DISC + spacing * 0.5;
    const top = d.f32(band & 0x7ff) - at * climb;
    const bottom = d.f32((band >>> 11) & 0x7ff) - (at + d.f32(band >>> 22)) * climb;
    return std.smoothstep(-soft, soft, height - bottom) * std.smoothstep(-soft, soft, top - height);
  };

  /** Return visibility for all casters in x and casters beyond the near cascades in y */
  const litBy = (at: number, position: d.v3f, spacing: number, banded: boolean) => {
    'use gpu';
    const climb = std.max(aim.$.climb, 0.004);
    const height = position.y + spacing * 0.5;
    const tops = read.$[at].tops;
    const distance = d.vec2f(read.$[at].all, read.$[at].far);
    const soft = distance * DISC + spacing * 0.5;
    const above = height - (d.vec2f(tops & (HELD - 1), tops >>> 16) / PARTS - distance * climb);
    let share = std.smoothstep(std.neg(soft), soft, above);

    if ((tops & HELD) !== 0) {
      if (banded) {
        share.x = std.min(share.x, 1 - coverOf(read.$[at].allBand, read.$[at].allAt, height, climb, spacing));
        share.y = std.min(share.y, 1 - coverOf(read.$[at].farBand, read.$[at].farAt, height, climb, spacing));
      }

      const roof = read.$[at].roof;
      const highest = d.f32(roof & 0x7ff);
      const slice = d.u32(std.max((highest - position.y) / SLICE, 0));
      if (position.y < highest && slice < SLICES && ((roof >>> (11 + slice)) & 1) !== 0) share.x = 0;
    }
    return share;
  };

  const litIn = (level: number, position: d.v3f, banded: boolean) => {
    'use gpu';
    const spacing = spacingOf(level);
    const corner = (position.xz - d.vec2f(aim.$.origins[level].xy)) / spacing - 0.5;
    const base = d.vec2i(std.floor(corner));
    const blend = std.fract(corner);
    let lit = d.vec2f();
    for (const z of tgpu.unroll([0, 1])) {
      for (const x of tgpu.unroll([0, 1])) {
        const cell = std.clamp(base + d.vec2i(x, z), d.vec2i(), d.vec2i(SPAN - 1));
        const share = litBy(indexOf(level, cell), position, spacing, banded);
        lit += share * (std.select(1 - blend.x, blend.x, x === 1) * std.select(1 - blend.y, blend.y, z === 1));
      }
    }
    return lit;
  };

  const litAt = (position: d.v3f, banded: boolean) => {
    'use gpu';
    const octave = octaveOf(position);
    const level = std.clamp(d.i32(std.floor(octave)), 0, LEVELS - 1);
    const lit = litIn(level, position, banded);
    const edge = std.saturate((octave - d.f32(level) - 0.7) / 0.3);
    if (edge <= 0 || level === LEVELS - 1) return lit;
    return std.mix(lit, litIn(level + 1, position, banded), edge);
  };

  const sunlit = (position: d.v3f) => {
    'use gpu';
    return litAt(position, true);
  };

  const nearestIn = (level: number, position: d.v3f) => {
    'use gpu';
    const spacing = spacingOf(level);
    const cell = std.clamp(d.vec2i(std.floor((position.xz - d.vec2f(aim.$.origins[level].xy)) / spacing)), d.vec2i(), d.vec2i(SPAN - 1));
    return litBy(indexOf(level, cell), position, spacing, false).x;
  };

  /**
   * Air samples move and accumulate over frames, so one column per level suffices.
   * Use the local roof but omit distant bands chosen specifically for the column surface
   */
  const airlit = (position: d.v3f) => {
    'use gpu';
    const octave = octaveOf(position);
    const level = std.clamp(d.i32(std.floor(octave)), 0, LEVELS - 1);
    const lit = nearestIn(level, position);
    const edge = std.saturate((octave - d.f32(level) - 0.7) / 0.3);
    if (edge <= 0 || level === LEVELS - 1) return lit;
    return std.mix(lit, nearestIn(level + 1, position), edge);
  };

  const levels = (1 << LEVELS) - 1;
  let next = 0;
  let frames = 0;
  let travel = 0;
  let warmAt = -1;
  let waiting = 0;
  /** Round-robin selection keeps frequent fine-level refills from starving coarser levels */
  let cursor = 0;
  const sun = [0, 0, 0];
  const aimed = {
    way: [0, 0] as [number, number],
    climb: 0,
    first: 0,
    origins: Array.from({ length: LEVELS }, (): [number, number, number, number] => [0, 0, 0, 0]),
  };

  return {
    sunlit,
    airlit,

    /** Trace every level on a new generation or a full refill. Otherwise spread pending levels across frames */
    record(frame: Frame, towards: ArrayLike<number>, refilled: number, generation: number) {
      const moved = Math.hypot(towards[0]! - sun[0]!, towards[1]! - sun[1]!, towards[2]! - sun[2]!);
      for (let axis = 0; axis < 3; axis++) sun[axis] = towards[axis]!;
      travel = Math.min(travel + moved, TRAVEL * LEVELS);
      const all = warmAt < generation || refilled === levels;
      warmAt = generation;

      let wanted = refilled === 0 || (waiting & refilled) !== 0 ? waiting & levels : 0;
      const turns = Math.max(Math.floor(travel / TRAVEL), ++frames >= EVERY ? 1 : 0);
      if (turns > 0) {
        for (let turn = 0; turn < turns; turn++) wanted |= 1 << ((next + turn) % LEVELS);
        next = (next + turns) % LEVELS;
        travel = Math.max(travel - turns * TRAVEL, 0);
        frames = 0;
      }

      let first = 0;
      let count = LEVELS;
      if (!all) {
        if (wanted === 0) {
          waiting |= refilled;
          return;
        }
        const after = wanted & ~((1 << cursor) - 1) || wanted;
        first = 31 - Math.clz32(after & -after);
        count = 1;
        cursor = (first + 1) % LEVELS;
      }
      const traced = ((1 << count) - 1) << first;
      waiting = (waiting | wanted | refilled) & ~traced;
      for (let level = first; level < first + count; level++) {
        aimed.origins[level]![0] = terrain.origins[level]!.x;
        aimed.origins[level]![1] = terrain.origins[level]!.y;
      }
      const across = Math.hypot(towards[0]!, towards[2]!) || 1;
      aimed.way[0] = towards[0]! / across;
      aimed.way[1] = towards[2]! / across;
      aimed.climb = towards[1]! / across;
      aimed.first = first;
      aim.write(aimed);
      const pass = frame.encoder.beginComputePass();
      trace.with(pass).dispatchWorkgroups(SPAN / 8, SPAN / 8, count);
      pass.end();
    },

    casters,

    initAsync: () => trace.initAsync(),

    destroy() {
      casters.destroy();
    },
  };
}
