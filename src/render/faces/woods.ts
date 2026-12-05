import { cameras } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRenderCommands, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { Kind, leafy, VOLUME } from '../../world/cells.ts';
import { GROVE, heightOf, PALM_TALL, treeOf, trunkOf } from '../../world/land.ts';
import * as recipesOf from '../../world/recipes.ts';
import { MARGIN, SPAN, type Terrain } from '../../terrain/terrain.ts';
import { HANDOVER, Shown } from '../lod.ts';
import type { Columns } from './columns.ts';
import { Corner } from './layout.ts';
import { AXES, axisOf, cornerOf, DIRECTION_SHIFT, OPEN, planeOf, shadeOf, sidesOf } from './pack.ts';

/**
 * The world's recipe trees listed near the eye: at most this many the volume reaches, over the
 * grove squares `WOODS_SQUARES` each way of the volume's middle, by a workgroup of `WOODS_LANES`.
 */
const WOODS_SQUARES = Math.ceil((HANDOVER[1] + GROVE * 2) / 8);
const WOODS_ACROSS = WOODS_SQUARES * 2 + 1;
const WOODS_LANES = 256;
export const WOODS_NEAR = Math.ceil(WOODS_ACROSS ** 2 / WOODS_LANES) * WOODS_LANES;
const NEAR_SHARE = WOODS_NEAR / WOODS_LANES;
/**
 * A world tree's fine twigs fade out between `TWIGS_FADE` cells from the eye, each run at its own
 * distance, counting its height only where it lies under the eye, so a giant's high limbs show over
 * an eye that stands near it; the thin wood that carries its masses, and a palm's, stand as far as
 * the volume reaches.
 */
const TWIGS_FADE = [24, 32] as const;
/** The highest a world tree's thin wood reaches over the land under it: an eye this far over the volume's reach sees none. */
const TWIGS_OVER = 48;
const WoodDraw = d.struct({ vertexCount: d.u32, instanceCount: d.u32, firstVertex: d.u32, firstInstance: d.u32 });
/** The near trees' feet, template words and first runs in the indirect twig draw. */
const Woods = d.struct({
  near: d.u32,
  nearTrees: d.arrayOf(d.vec4i, WOODS_NEAR),
  nearFirst: d.arrayOf(d.u32, WOODS_NEAR),
});
const primitive = { cullMode: 'back' } as const;

/**
 * The recipe trees' thin wood, a run under a cell thick a box of six faces: the bench's trees', and
 * the world's trees' the volume reaches, which a kernel lists with the runs each draws.
 */
export function createWoods(root: TgpuRoot, terrain: Terrain, columns: Columns, shown: TgpuUniform<typeof Shown>) {
  const { where, recipes } = terrain;
  const { columnAt, groundHeld, groundUnder } = columns;
  const woods = root.createBuffer(Woods).$usage('storage');
  const woodsRead = woods.as('readonly');
  const woodsListing = woods.as('mutable');
  const twigDraws = root.createBuffer(WoodDraw).$usage('storage', 'indirect');
  const twigDrawing = twigDraws.as('mutable');
  const nearCount = tgpu.workgroupVar(d.atomic(d.u32));
  const sums = tgpu.workgroupVar(d.arrayOf(d.u32, WOODS_LANES));
  /** Whether the eye stands near enough the land for the world trees' thin wood to show. */
  let twigged = true;

  /** The first of each lane's `mine` over the workgroup's lanes before it, and their whole sum at `sums`' last. */
  const scanned = (lid: number, mine: number) => {
    'use gpu';
    sums.$[lid] = mine;
    std.workgroupBarrier();
    for (let step = d.u32(1); step < WOODS_LANES; step *= 2) {
      const before = std.select(d.u32(0), sums.$[std.max(lid, step) - step], lid >= step);
      std.workgroupBarrier();
      sums.$[lid] += before;
      std.workgroupBarrier();
    }
    return sums.$[lid] - mine;
  };
  /** How many of its runs a listed near tree draws: all, or past the twigs' fade its stem and carrying wood, which come first. */
  const listedRuns = (word: number) => {
    'use gpu';
    const template = recipes.table.$.templates[recipesOf.treeTemplateOf(word)];
    return std.select(template.runs.y, std.min(template.boxed, template.runs.y), (word & recipesOf.CARRYING_ONLY) !== 0);
  };
  const listWoods = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [WOODS_LANES], in: { lid: d.builtin.localInvocationIndex } })(({ lid }) => {
      'use gpu';
      if (lid === 0) std.atomicStore(nearCount.$, 0);
      std.workgroupBarrier();
      const volume = where.$.levels[0].xy + MARGIN;
      const centre = d.vec2f(volume) + VOLUME / 2;
      const from = std.bitShiftRight(d.vec2i(std.floor(centre)), d.vec2u(3)) - WOODS_SQUARES;
      for (let i = lid; i < WOODS_ACROSS * WOODS_ACROSS; i += WOODS_LANES) {
        const square = from + d.vec2i(d.i32(i % WOODS_ACROSS), d.i32(std.intdiv(i, WOODS_ACROSS)));
        const trunk = trunkOf(square * GROVE);
        // The scan fits inside level 0's map on every side of the volume centre
        const column = columnAt(0, trunk - where.$.levels[0].xy);
        if (!recipes.replaces(column)) continue;
        const tree = treeOf(column);
        const off = std.abs(d.vec2f(trunk) + 0.5 - centre);
        const palm = tree.leaf === Kind.leaf && tree.tall === PALM_TALL;
        const fine = shown.$.twigs !== 0 && (palm || std.length(off) < TWIGS_FADE[1] + GROVE * 2);
        // A felled tree's word is 0: nothing stands there to list
        const grown = recipes.wordOf(trunk, column);
        if (grown === 0) continue;
        const word = d.i32(grown) | std.select(d.i32(recipesOf.CARRYING_ONLY), d.i32(0), fine);
        const at = std.atomicAdd(nearCount.$, 1);
        woodsListing.$.nearTrees[at] = d.vec4i(trunk.x, heightOf(column) + tree.rise, trunk.y, word);
      }
      std.workgroupBarrier();
      std.storageBarrier();
      const near = std.atomicLoad(nearCount.$);
      // The near trees' runs, a lane's share of trees in turn
      let runs = d.u32(0);
      for (let k = d.u32(0); k < NEAR_SHARE; k++) {
        const t = lid * NEAR_SHARE + k;
        if (t < near) runs += listedRuns(d.u32(woodsListing.$.nearTrees[t].w));
      }
      let first = scanned(lid, runs);
      for (let k = d.u32(0); k < NEAR_SHARE; k++) {
        const t = lid * NEAR_SHARE + k;
        if (t >= near) continue;
        woodsListing.$.nearFirst[t] = first;
        first += listedRuns(d.u32(woodsListing.$.nearTrees[t].w));
      }
      if (lid === WOODS_LANES - 1) twigDrawing.$ = WoodDraw({ vertexCount: 36, instanceCount: sums.$[lid], firstVertex: 0, firstInstance: 0 });
      if (lid === 0) woodsListing.$.near = near;
    }),
  });
  /** The near tree whose runs hold `instance`. */
  const woodOf = (instance: number) => {
    'use gpu';
    let low = d.u32(0);
    let high = woodsRead.$.near;
    for (let k = 0; k < 12; k++) {
      if (high - low <= 1) break;
      const middle = std.intdiv(low + high, 2);
      if (woodsRead.$.nearFirst[middle] <= instance) low = middle;
      else high = middle;
    }
    return low;
  };

  /**
   * A corner of the recipes' thin wood: a run under a cell thick is a box of six faces, open at
   * every corner and lit as the volume's wood, drawn as far as the volume hands over. Sunken stems
   * follow the ground down where it falls away from the trunk.
   */
  const twigCorner = (vertexIndex: number, foot: d.v3f, low: d.v3f, high: d.v3f, thin: boolean, kind: number) => {
    'use gpu';
    const direction = d.u32(std.intdiv(vertexIndex, 6));
    const along = sidesOf(direction);
    const uv = cornerOf(vertexIndex);
    const size = high - low;
    const out = d.vec3f(AXES.$[axisOf(direction)]);
    const wayX = d.vec3f(AXES.$[along.x]);
    const wayY = d.vec3f(AXES.$[along.y]);
    const lift = std.select(std.dot(out, size), d.f32(0), (direction & 1) === 1);
    let world = foot + low + out * lift + wayX * (uv.x * std.dot(wayX, size)) + wayY * (uv.y * std.dot(wayY, size));
    // Each corner follows the ground under it, so the plates' tops slope with it and meet
    // unstepped; past level 0's map the root keeps its own shape
    if (thin && low.y < -1 && groundHeld(world.xz) && groundHeld(foot.xz + 0.5)) world = world + d.vec3f(0, std.min(groundUnder(world.xz) - groundUnder(foot.xz + 0.5), 0), 0);
    let position = cameras.current.$.viewProjection * d.vec4f(world, 1);
    if (!thin) position = d.vec4f(2, 2, 2, 1);
    // Thin wood lays its bark centred across it, and along it where it runs twice as long one way
    // on the face, so the pattern's edges, a cell's sides, never cross its face
    const middle = planeOf(foot + (low + high) * 0.5, axisOf(direction));
    const extent = std.abs(planeOf(size, axisOf(direction)));
    const grain = std.select(d.vec2f(middle.x, 1), d.vec2f(middle.y, 2), extent.x > extent.y * 2);
    return Corner({
      position,
      near: world - cameras.current.$.position,
      across: uv,
      shape: direction << DIRECTION_SHIFT,
      shade: shadeOf(d.u32(OPEN), kind, d.u32(0), d.u32(std.max(world.y, 0))),
      trunk: std.select(d.vec2f(), grain, !leafy(kind)),
    });
  };
  /** A corner of the bench's trees' thin wood, as far as the finest ring reaches; past it the coarser rings draw it a cell across. */
  const benchTwigAt = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    const run = recipes.table.$.runs[instanceIndex];
    const template = recipes.table.$.templates[run.tree];
    const foot = d.vec3f(recipes.table.$.trees[run.tree].foot);
    const held = foot.xz - d.vec2f(where.$.levels[0].xy);
    // A template's wood that carries a mass comes first; a palm's fronds are its leaves
    const carried = instanceIndex - template.runs.x < template.boxed || run.kind === Kind.frond || shown.$.twigs !== 0;
    const thin = run.radius < recipesOf.FULL && carried && std.all(std.ge(held, d.vec2f())) && std.all(std.lt(held, d.vec2f(SPAN)));
    return twigCorner(vertexIndex, foot, run.low, run.high, thin, run.kind);
  };
  /** A corner of the thin wood of the world's recipe trees the volume reaches, turned as each tree turns its template. */
  const worldTwigAt = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    const t = woodOf(instanceIndex);
    const wood = woodsRead.$.nearTrees[t];
    const word = d.u32(wood.w);
    const template = recipes.table.$.templates[recipesOf.treeTemplateOf(word)];
    const index = instanceIndex - woodsRead.$.nearFirst[t];
    const run = recipes.table.$.runs[template.runs.x + index];
    const turned = recipes.turnedBounds(run.low, run.high, recipesOf.treeTurnOf(word));
    const foot = d.vec3f(wood.xyz);
    const middle = foot + (turned.low + turned.high) * 0.5;
    randf.seed3(std.floor(middle * 4));
    const gone = std.mix(TWIGS_FADE[0], TWIGS_FADE[1], randf.sample());
    const eye = cameras.current.$.position;
    const away = d.vec3f(middle.x - eye.x, std.max(eye.y - middle.y, 0), middle.z - eye.z);
    const kept = recipesOf.crownOf(word) === Kind.frond || index < template.boxed || std.length(away) < gone;
    return twigCorner(vertexIndex, foot, turned.low, turned.high, run.radius < recipesOf.FULL && kept, run.kind);
  };

  return {
    read: woodsRead,
    bench: {
      Vertex: Corner,
      at: benchTwigAt,
      primitive,
      draw: (pass: TgpuRenderCommands) => {
        if (recipes.runCount) pass.draw(36, recipes.runCount);
      },
    },
    world: {
      Vertex: Corner,
      at: worldTwigAt,
      primitive,
      draw: (pass: TgpuRenderCommands) => {
        if (twigged) pass.drawIndirect(twigDraws);
      },
    },
    /** Whether an eye `over` the land under it, if any, stands near enough the land for the world trees' thin wood to show. */
    update(over: number | undefined) {
      twigged = over === undefined || over < VOLUME / 2 + TWIGS_OVER;
    },
    /** Lists the near trees again when the volume or either of the two finest rings, as `regions` has a bit for each, lists again. */
    record(pass: TgpuComputePass, regions: number) {
      if (regions & 0b111) listWoods.with(pass).dispatchWorkgroups(1);
    },
    pipelines: [listWoods],
    destroy() {
      for (const made of [woods, twigDraws]) made.destroy();
    },
  };
}
