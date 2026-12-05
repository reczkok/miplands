import { type Frame } from '@typegpu/kit';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { PHONE } from '../app/reach.ts';
import { CEILING } from '../world/cells.ts';
import { heightOf, surfaceOf, wetOf } from '../world/land.ts';
import { bottomOf, topOf } from '../world/runs.ts';
import { HANDLES, LEVELS, octaveOf, SPAN, WATERS, type Terrain } from './terrain.ts';

/** How far towards the sun a column looks for land that shades it, in cells. */
const LOOK = 16000;
/**
 * Steps grow with distance by this share, past a column of the level they read. A step reads the
 * coarsest level it needs by its distance alone, a level for up to `COLUMNS` of its columns, so
 * every step a column that its level serves takes falls inside the level it reads, wherever the
 * levels stand, and finds the same casters.
 */
const STRIDE = 0.025;
const COLUMNS = 34;
const STEPS = 450;
/**
 * The next level in turn traces again after this many frames, or for each time the sun moves
 * this far as a unit direction, as far as it moves over those frames at the day's own pace and
 * 60 frames a second: however fast the day runs, a level's shadows lag the sun by no more. A phone
 * traces half as often.
 */
const EVERY = PHONE ? 8 : 4;
const TRAVEL = PHONE ? 1.1e-3 : 5.6e-4;
/** The sun's disc is this wide, in radians: a shadow's edge softens with its caster's distance. */
const DISC = 0.0093;
/**
 * Under a column's own floating stretches its points are lit or shaded in slices this many cells
 * deep, `SLICES` of them down from the highest stretch's bottom, and below them by the bands
 * alone; a stretch reaches towards the sun over at most `REACHES` of the level's columns.
 */
const SLICE = 3;
const SLICES = 21;
/** A column's tops carry this bit when it holds a floating stretch's band or a roof. */
const HELD = 1 << 15;
/** A caster's top is kept in sixteenths of a cell, so a shadow's edge moves on as the sun turns rather than stepping a cell. */
const PARTS = 16;
const REACHES = 32;

const Aim = d.struct({
  /** The way towards the sun over the land, and how fast its rays climb per cell across. */
  way: d.vec2f,
  climb: d.f32,
  /** The first level traced, one a layer of the dispatch from it. */
  first: d.u32,
  /** Each level's column (0, 0) when it was last traced, which its casters keep. */
  origins: d.arrayOf(d.vec4i, LEVELS),
});

/**
 * A column's casters, from every caster and from those past the cascades' reach. The land, the
 * stretches from the ground up: the top and distance of the one that shades the column most, the
 * tops packed low then high in sixteenths of a cell, the low with `HELD` when a band or a roof follows. A floating stretch: the one that covers the column's top best, its
 * top, bottom and how far the ray runs under or through it, in 11, 11 and 10 bits, 0 for none,
 * and the distance where the ray meets it. The roof: the bottom of the column's own highest
 * stretch over a gap in 11 bits, 0 for none, then a bit for each slice under it whose sun ray
 * climbs into one of the column's own stretches before that ends towards the sun.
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
 * Creates the land's horizon towards the sun: for each column of each level, the land that shades
 * it most, found by stepping towards the sun through the levels. A caster's shadow over the column
 * is kept as a height and a distance, so the shadow follows the sun's height between the frames
 * that trace a level again. It casts the mountains' long shadows past the cascades, across the
 * whole view, from the same columns the land is drawn from.
 */
export function create(root: TgpuRoot, terrain: Terrain, near: number) {
  const casters = root.createBuffer(Casters).$usage('storage');
  const aim = root.createUniform(Aim);
  const map = terrain.maps.as('readonly');
  const written = casters.as('mutable');
  const read = casters.as('readonly');

  /** The column a point lies over in a level's map, which may lie outside it. */
  const cellOf = (level: number, xz: d.v2f) => {
    'use gpu';
    return d.vec2i(std.floor((xz - d.vec2f(terrain.where.$.levels[level].xy)) / d.f32(d.i32(1) << d.u32(level))));
  };
  const inside = (cell: d.v2i) => {
    'use gpu';
    return cell.x >= 0 && cell.y >= 0 && cell.x < SPAN && cell.y < SPAN;
  };
  const indexOf = (level: number, cell: d.v2i) => {
    'use gpu';
    return d.u32((level * SPAN + cell.y) * SPAN + cell.x);
  };

  /** The top of a level's column's ground stretch: its height, or its first stretch's top where it holds stretches. */
  const groundOf = (index: number) => {
    'use gpu';
    const block = map.$[HANDLES + index];
    return std.select(d.f32(heightOf(map.$[index])), d.f32(topOf(map.$[block + 1])), block !== 0);
  };
  /**
   * The land's height at `at` in a level, between its four nearest columns, so a step's caster
   * rises and falls smoothly as the sun turns its ray across the columns.
   */
  const groundAt = (level: number, at: d.v2f) => {
    'use gpu';
    const corner = (at - d.vec2f(terrain.where.$.levels[level].xy)) / d.f32(d.i32(1) << d.u32(level)) - 0.5;
    const base = d.vec2i(std.floor(corner));
    const blend = std.fract(corner);
    const low = d.vec2i(0);
    const high = d.vec2i(SPAN - 1);
    const near = groundOf(indexOf(level, std.clamp(base, low, high)));
    const across = groundOf(indexOf(level, std.clamp(base + d.vec2i(1, 0), low, high)));
    const ahead = groundOf(indexOf(level, std.clamp(base + d.vec2i(0, 1), low, high)));
    const far = groundOf(indexOf(level, std.clamp(base + d.vec2i(1, 1), low, high)));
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
      const spacing = d.f32(d.i32(1) << traced);
      const from = d.vec2f(aim.$.origins[level].xy) + (d.vec2f(id.xy) + 0.5) * spacing;
      const climb = std.max(aim.$.climb, 0.004);
      const own = indexOf(level, d.vec2i(id.xy));
      const word = map.$[WATERS + own];
      const top = d.f32(heightOf(map.$[own]));
      // The column's top, or its water's where that stands higher, at the height its points are read at
      const shown = std.select(top, std.max(top, surfaceOf(word)), wetOf(word)) + spacing * 0.5;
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
            // How far towards the sun the stretch runs on, through the columns that hold it or land up to it
            let reach = spacing * 0.5;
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
              reach = (d.f32(k) + 0.5) * spacing;
            }
            for (let slice = d.u32(0); slice < SLICES; slice++) {
              const height = highest - SLICE * (d.f32(slice) + 0.5);
              if (height < bottom && bottom - height <= reach * climb) shaded |= d.u32(1) << slice;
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
        const step = std.max(d.f32(d.i32(1) << d.u32(reading)), along * STRIDE);
        const block = map.$[HANDLES + index];
        // The land is the stretch from the ground; each stretch over a gap shades a band of heights
        const land = groundAt(reading, at);
        // The stretch over a gap the last step crossed best, its bottom, top and where the ray met it
        let crossed = d.vec3f(0, 0, -1);
        if (block !== 0) {
          const count = map.$[block] & 0xffff;
          let best = d.f32(-1e9);
          for (let i = d.u32(2); i <= count; i++) {
            const run = map.$[block + i];
            const bottom = d.f32(bottomOf(run));
            const top = d.f32(topOf(run));
            // A stretch that meets the one the last step crossed is the same piece, met where that one was
            const start = std.select(along, last.z, last.z >= 0 && bottom <= last.y && top >= last.x);
            // How far inside the band the column's top lies, as the ray crosses the piece up to this step's end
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
        // Nothing farther can rise over the shade found past the cascades' reach
        if (along >= reach && CEILING - along * climb < far.x - far.y * climb) break;
        along += step;
      }
      written.$[own] = Column({
        tops: d.u32(std.min(std.max(all.x, 0) * PARTS, HELD - 1)) | (d.u32(std.min(std.max(far.x, 0) * PARTS, 0xffff)) << 16) | std.select(d.u32(0), d.u32(HELD), (allBand | farBand | roof) !== 0),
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

  /**
   * How much of a point at `height` a floating stretch's band covers, from its top and bottom as the
   * ray crosses it from `at` cells off over the length the band packs; none where the band is 0.
   */
  const coverOf = (band: number, at: number, height: number, climb: number, spacing: number) => {
    'use gpu';
    if (band === 0) return d.f32(0);
    const soft = at * DISC + spacing * 0.5;
    const top = d.f32(band & 0x7ff) - at * climb;
    const bottom = d.f32((band >>> 11) & 0x7ff) - (at + d.f32(band >>> 22)) * climb;
    return std.smoothstep(-soft, soft, height - bottom) * std.smoothstep(-soft, soft, top - height);
  };

  /**
   * The share of sunlight past the land that the column at `at` of a level `spacing` cells wide
   * lets reach a point, from every caster, then from those past the cascades' reach alone. The land
   * shades what lies under its shade, a floating stretch's band what lies within it when `banded`,
   * and a column's own floating stretches what lies under them where the sun's ray climbs into them.
   */
  const litBy = (at: number, position: d.v3f, spacing: number, banded: boolean) => {
    'use gpu';
    const climb = std.max(aim.$.climb, 0.004);
    const height = position.y + spacing * 0.5;
    const tops = read.$[at].tops;
    const distance = d.vec2f(read.$[at].all, read.$[at].far);
    // A level's own step and the sun's disc soften the edge of a far caster's shadow
    const soft = distance * DISC + spacing * 0.5;
    const above = height - (d.vec2f(d.f32(tops & (HELD - 1)), d.f32(tops >>> 16)) / PARTS - distance * climb);
    let share = std.smoothstep(std.neg(soft), soft, above);
    if ((tops & HELD) !== 0) {
      // Casters that shade one point take the darker of their shares, as one shadow
      if (banded) {
        share.x = std.min(share.x, 1 - coverOf(read.$[at].allBand, read.$[at].allAt, height, climb, spacing));
        share.y = std.min(share.y, 1 - coverOf(read.$[at].farBand, read.$[at].farAt, height, climb, spacing));
      }
      // Under the column's own floating stretches, the slice the point lies in says whether its sun ray meets them
      const roof = read.$[at].roof;
      const highest = d.f32(roof & 0x7ff);
      const slice = d.u32(std.max((highest - position.y) / SLICE, 0));
      if (position.y < highest && slice < SLICES && ((roof >>> (11 + slice)) & 1) !== 0) share.x = 0;
    }
    return share;
  };

  /** The share of sunlight past the land in one level, as `litBy` gives it, read between its four nearest columns. */
  const litIn = (level: number, position: d.v3f, banded: boolean) => {
    'use gpu';
    const spacing = d.f32(d.i32(1) << d.u32(level));
    const corner = (position.xz - d.vec2f(aim.$.origins[level].xy)) / spacing - 0.5;
    const base = d.vec2i(std.floor(corner));
    const blend = std.fract(corner);
    let lit = d.vec2f(0);
    for (const z of tgpu.unroll([0, 1])) {
      for (const x of tgpu.unroll([0, 1])) {
        const cell = std.clamp(base + d.vec2i(x, z), d.vec2i(0), d.vec2i(SPAN - 1));
        const share = litBy(indexOf(level, cell), position, spacing, banded);
        lit += share * (std.select(1 - blend.x, blend.x, x === 1) * std.select(1 - blend.y, blend.y, z === 1));
      }
    }
    return lit;
  };

  /** The share of sunlight through the levels about a point, chosen by its distance from the eye and blended into the next over the outer part of each. */
  const litAt = (position: d.v3f, banded: boolean) => {
    'use gpu';
    const octave = octaveOf(position);
    const level = std.clamp(d.i32(std.floor(octave)), 0, LEVELS - 1);
    const lit = litIn(level, position, banded);
    const edge = std.saturate((octave - d.f32(level) - 0.7) / 0.3);
    if (edge <= 0 || level === LEVELS - 1) return lit;
    return std.mix(lit, litIn(level + 1, position, banded), edge);
  };

  /**
   * The share of sunlight that the land and its floating stretches let reach a point of a
   * surface, from every caster and from those past the cascades' reach alone. The level read is
   * chosen by the point's distance from the eye and blended into the next over the outer part of
   * each, so it moves with the eye and never steps when a level does.
   */
  const sunlit = (position: d.v3f) => {
    'use gpu';
    return litAt(position, true);
  };

  /** The share of sunlight past the land that the nearest column of one level lets reach a point of the air, as `litBy` gives it without bands. */
  const nearestIn = (level: number, position: d.v3f) => {
    'use gpu';
    const spacing = d.f32(d.i32(1) << d.u32(level));
    const cell = std.clamp(d.vec2i(std.floor((position.xz - d.vec2f(aim.$.origins[level].xy)) / spacing)), d.vec2i(0), d.vec2i(SPAN - 1));
    return litBy(indexOf(level, cell), position, spacing, false).x;
  };

  /**
   * The share of sunlight that the land lets reach a point of the air, from every caster: the
   * bands of floating stretches, which a column keeps for its top, are left out, and a column's
   * own floating stretches still shade the air under them as they shade its points. It reads the
   * nearest column rather than the four nearest, blended into the next level as `sunlit` is, so a
   * point keeps its light as the eye moves: the air is sampled at places that move each frame and
   * averaged over frames, which smooths the columns' steps.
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
  /** The generation every level last traced for. */
  let warmAt = -1;
  /** The levels refilled since they were last traced. */
  let waiting = 0;
  /** The level a spread trace looks at first, so the finest, which a flight refills most, starves none. */
  let cursor = 0;
  const sun = [0, 0, 0];
  const origins = Array.from({ length: LEVELS }, () => d.vec4i());

  return {
    sunlit,
    airlit,

    /**
     * Traces the levels the land filled again, on the next frame that fills none or when one fills
     * again, and the next in turn as `EVERY` and `TRAVEL` say, towards the sun, one a frame in turn,
     * or all of them on the first frame of a `generation` or once every level filled again. A level
     * keeps its casters where it stood when traced, which still hold every column it serves.
     * `refilled` has a bit per level; `towards` is the direction to the sun.
     */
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
      // Every level traces at the start of a generation or once every level filled again; else one
      // level a frame, in turn from the cursor, and the rest wait, so the levels a fast flight refills spread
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
        origins[level]!.x = terrain.origins[level]!.x;
        origins[level]!.y = terrain.origins[level]!.y;
      }
      const across = Math.hypot(towards[0]!, towards[2]!) || 1;
      aim.write({
        way: d.vec2f(towards[0]! / across, towards[2]! / across),
        climb: towards[1]! / across,
        first,
        origins,
      });
      const pass = frame.encoder.beginComputePass();
      trace.with(pass).dispatchWorkgroups(SPAN / 8, SPAN / 8, count);
      pass.end();
    },

    /** Each column's casters as the levels last traced them, for tests. */
    casters,

    initAsync: () => trace.initAsync(),

    destroy() {
      casters.destroy();
    },
  };
}
