import { type Frame } from '@typegpu/kit';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { CEILING } from './cells.ts';
import { heightOf } from './land.ts';
import { LEVELS, octaveOf, SPAN, type Terrain } from './terrain.ts';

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
 * 60 frames a second: however fast the day runs, a level's shadows lag the sun by no more.
 */
const EVERY = 4;
const TRAVEL = 5.6e-4;
/** The sun moving this far in a frame has jumped, as a skip of the hour does: every level traces again. */
const JUMP = 0.01;
/** The sun's disc is this wide, in radians: a shadow's edge softens with its caster's distance. */
const DISC = 0.0093;

const Aim = d.struct({
  /** The way towards the sun over the land, and how fast its rays climb per cell across. */
  way: d.vec2f,
  climb: d.f32,
  /** Casters nearer than this the cascades hold; the second answer leaves them out. */
  near: d.f32,
  levels: d.u32,
  /** Each level's column (0, 0) when it was last traced, which its casters keep. */
  origins: d.arrayOf(d.vec4i, LEVELS),
});

/** A column's casters: the height and distance of the one that shades it most, all and far. */
const Casters = d.arrayOf(d.vec4f, LEVELS * SPAN * SPAN);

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

  const trace = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [8, 8],
      in: { id: d.builtin.globalInvocationId },
    })(({ id }) => {
      'use gpu';
      if (id.x >= SPAN || id.y >= SPAN || id.z >= LEVELS) return;
      if (((aim.$.levels >>> id.z) & 1) === 0) return;
      const level = d.i32(id.z);
      const spacing = d.f32(d.i32(1) << id.z);
      const from = d.vec2f(aim.$.origins[level].xy) + (d.vec2f(id.xy) + 0.5) * spacing;
      const climb = std.max(aim.$.climb, 0.004);
      let all = d.vec2f(-1e4, 0);
      let far = d.vec2f(-1e4, 0);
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
        const top = d.f32(heightOf(map.$[indexOf(reading, cell)]));
        const shade = top - along * climb;
        if (shade > all.x - all.y * climb) all = d.vec2f(top, along);
        if (along >= aim.$.near && shade > far.x - far.y * climb) far = d.vec2f(top, along);
        // Nothing farther can rise over the shade found past the cascades' reach
        if (along >= aim.$.near && CEILING - along * climb < far.x - far.y * climb) break;
        along += std.max(d.f32(d.i32(1) << d.u32(reading)), along * STRIDE);
      }
      written.$[indexOf(level, d.vec2i(id.xy))] = d.vec4f(all, far);
    }),
  });

  /**
   * The share of sunlight past the land in one level, read between its four nearest columns: from
   * every caster, then from those past the cascades' reach alone.
   */
  const litIn = (level: number, position: d.v3f) => {
    'use gpu';
    const spacing = d.f32(d.i32(1) << d.u32(level));
    const corner = (position.xz - d.vec2f(aim.$.origins[level].xy)) / spacing - 0.5;
    const base = d.vec2i(std.floor(corner));
    const blend = std.fract(corner);
    const climb = std.max(aim.$.climb, 0.004);
    let lit = d.vec2f(0);
    for (const z of tgpu.unroll([0, 1])) {
      for (const x of tgpu.unroll([0, 1])) {
        const cell = std.clamp(base + d.vec2i(x, z), d.vec2i(0), d.vec2i(SPAN - 1));
        const found = read.$[indexOf(level, cell)];
        const distance = d.vec2f(found.y, found.w);
        // A level's own step and the sun's disc soften the edge of a far caster's shadow
        const soft = distance * DISC + spacing * 0.5;
        const above = position.y + spacing * 0.5 - (d.vec2f(found.x, found.z) - distance * climb);
        const share = std.smoothstep(std.neg(soft), soft, above);
        lit += share * (std.select(1 - blend.x, blend.x, x === 1) * std.select(1 - blend.y, blend.y, z === 1));
      }
    }
    return lit;
  };

  /**
   * The share of sunlight that the land lets reach a point, from every caster and from those past
   * the cascades' reach alone. The level read is chosen by the point's distance from the eye and
   * blended into the next over the outer part of each, so it moves with the eye and never steps
   * when a level does.
   */
  const sunlit = (position: d.v3f) => {
    'use gpu';
    const octave = octaveOf(position);
    const level = std.clamp(d.i32(std.floor(octave)), 0, LEVELS - 1);
    const lit = litIn(level, position);
    const edge = std.saturate((octave - d.f32(level) - 0.7) / 0.3);
    if (edge <= 0 || level === LEVELS - 1) return lit;
    return std.mix(lit, litIn(level + 1, position), edge);
  };

  const levels = (1 << LEVELS) - 1;
  let next = 0;
  let frames = 0;
  let travel = 0;
  let pending = levels;
  /** The levels refilled since they were last traced. */
  let waiting = 0;
  const sun = [0, 0, 0];
  const origins = Array.from({ length: LEVELS }, () => d.vec4i());

  return {
    sunlit,

    /**
     * Traces the levels the land filled again, on the next frame that fills none or when one fills
     * again, and the next in turn as `EVERY` and `TRAVEL` say, towards the sun, or all of them once
     * the sun jumps. A level keeps its casters where it stood when traced, which still hold every
     * column it serves. `refilled` has a bit per level; `towards` is the direction to the sun.
     */
    record(frame: Frame, towards: ArrayLike<number>, refilled: number) {
      const moved = Math.hypot(towards[0]! - sun[0]!, towards[1]! - sun[1]!, towards[2]! - sun[2]!);
      if (moved > JUMP) pending = levels;
      for (let axis = 0; axis < 3; axis++) sun[axis] = towards[axis]!;
      travel = Math.min(travel + moved, TRAVEL * LEVELS);
      const due = refilled === 0 || (waiting & refilled) !== 0 ? waiting : 0;
      let traced = (due | pending) & levels;
      const turns = Math.max(Math.floor(travel / TRAVEL), ++frames >= EVERY ? 1 : 0);
      if (turns > 0) {
        for (let turn = 0; turn < turns; turn++) traced |= 1 << ((next + turn) % LEVELS);
        next = (next + turns) % LEVELS;
        travel = Math.max(travel - turns * TRAVEL, 0);
        frames = 0;
      }
      pending = 0;
      waiting = (waiting | refilled) & ~traced;
      if (traced === 0) return;
      for (let level = 0; level < LEVELS; level++) {
        if (((traced >> level) & 1) === 0) continue;
        origins[level]!.x = terrain.origins[level]!.x;
        origins[level]!.y = terrain.origins[level]!.y;
      }
      const across = Math.hypot(towards[0]!, towards[2]!) || 1;
      aim.write({
        way: d.vec2f(towards[0]! / across, towards[2]! / across),
        climb: towards[1]! / across,
        near,
        levels: traced,
        origins,
      });
      const pass = frame.encoder.beginComputePass();
      trace.with(pass).dispatchWorkgroups(SPAN / 8, SPAN / 8, LEVELS);
      pass.end();
    },

    initAsync: () => trace.initAsync(),

    destroy() {
      casters.destroy();
    },
  };
}

export type Horizon = ReturnType<typeof create>;
