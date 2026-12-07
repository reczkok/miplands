import { cameras, materials, passes, readback, shading, type Frame } from '@typegpu/kit';
import { perlin2d, randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRenderPass, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { PHONE } from '../app/reach.ts';
import { SIDE } from '../world/bricks.ts';
import { VOLUME } from '../world/cells.ts';
import { aerationOf, Edge, edgeOf } from './edges.ts';
import { DEEP, FROTH, SHALLOW, WET, type Fluid } from './fluid.ts';

/** Vertical acceleration in cells/s² and initial downward speed in cells/s */
const PULL = 25;
const LEAVES = 1.2;

const STRAND = 0.14;
/** Narrower handover bands on phones limit how many pixels sample several strand patterns */
const PIVOTS = 8;
const HANDOVER = PHONE ? 16 : 8;
/** Strand ridges are subpixel on phones */
const RIDGED = !PHONE;
const NOWHERE = d.vec4f(0, 0, 2, 1);

/** Horizontal launch speed ranges from thin to thick flow. Short drops hug the riser */
const LAUNCH = [1, 3.2] as const;
const SHORT = [1.2, 1.8] as const;
const HUG = 0.3;
/** A cascade lands at another lip */
const CASCADE = 16;
const THICKNESS = [0.05, 0.2] as const;
const STYLED = [2.5, 5] as const;
const SINK = 0.12;
const RAGGED = 0.6;
const SOFT = 0.2;

/** Limit horizontal reach to the next raised bed or downward step in the receiving water */
const LEVEL = 0.3;
const REACHES = 6;
const THROWN = 0.1;

/** Quantise block heights, thickness and horizontal offsets so adjacent falls form a continuous slab */
const SLAB = [0.15, 0.5] as const;
const SLAB_RISES = 0.5;
const SUNK = 0.1;
const STEPS = PHONE ? 8 : 12;
const SNAP = 0.125;
const BLOCK = 6 * 6;
const BLOCKS = STEPS * BLOCK;
/** Measure optical depth through neighbouring blocks to hide seams in a straight curtain */
const RUNS_ON = 3;
/** Overlap neighbouring blocks to close subpixel gaps */
const OVERLAP = 0.02;

/** Tall falls aerate as they descend. Short steps whiten with the power they dissipate */
const GLASSY = 0.12;
const BREAKUP = 6;
const AIRS = 0.8;
const BREAKS_UP = 4;
const LANDING = 1;
const FRAYS = 0.45;
const CHURNED = 0.35;
const BROKEN = 0.9;

/** Absorption follows the ray through the curtain. Choose deep-water colour from its width across the flow */
const CLEAR = 0.45;
const AIRED = 5;
const STREAKING = { runs: 2.4, across: 0.3, along: 4, round: 0.35 } as const;
const BETWEEN = 0.35;
const STRANDS = 0.3;
const COVERS = 0.9;
const GLOSSY = 0.15;
const SPLASH = 0.85;
const POURS = [0.2, 1.2] as const;
const CURTAIN = { wide: 0.8, white: 0.8, aired: 0.45 } as const;
const EDGE = { turns: 0.6, fine: 2.5, thins: 0.6 } as const;

const FACES = 4096;
const ROUND = 0.35;
/** Join adjacent falls when both lips and feet agree within this height tolerance */
const JOINS = 2;
/** Brief interruptions keep a fall continuous. A fresh front starts only after the lip has dried */
const GROWS = { soft: 0.5, ragged: 0.35, grace: 0.3, dry: 1 } as const;
const WHOLE = 1e4;
/** Backdate an already flowing fall so its leading edge is below the foot */
const AGES = Math.sqrt((2 * WHOLE) / PULL) + 1;

/** Normal axis, high-side flag and tangent axes in outward winding order */
const BOX_FACES = tgpu.const(d.arrayOf(d.vec4u, 6), [
  d.vec4u(0, 0, 2, 1),
  d.vec4u(0, 1, 1, 2),
  d.vec4u(1, 0, 0, 2),
  d.vec4u(1, 1, 2, 0),
  d.vec4u(2, 0, 1, 0),
  d.vec4u(2, 1, 0, 1),
]);
const QUAD_CORNERS = tgpu.const(d.arrayOf(d.vec2f, 6), [
  d.vec2f(),
  d.vec2f(1, 0),
  d.vec2f(1, 1),
  d.vec2f(0, 0),
  d.vec2f(1, 1),
  d.vec2f(0, 1),
]);
const Corner = d.struct({ position: d.vec3f, normal: d.vec3f });

const boxCornerOf = (low: d.v3f, high: d.v3f, index: number) => {
  'use gpu';
  const face = BOX_FACES.$[std.intdiv(index, 6)];
  const corner = QUAD_CORNERS.$[index % 6];
  let position = d.vec3f(low);
  let normal = d.vec3f();
  position[face.x] = std.select(low[face.x], high[face.x], face.y === 1);
  position[face.z] = std.mix(low[face.z], high[face.z], corner.x);
  position[face.w] = std.mix(low[face.w], high[face.w], corner.y);
  normal[face.x] = std.select(d.f32(-1), 1, face.y === 1);
  return Corner({ position, normal });
};

const snapped = (x: number) => {
  'use gpu';
  return std.round(x / SNAP) * SNAP;
};

const outAt = (speed: number, dropped: number) => {
  'use gpu';
  return speed * std.sqrt((2 * std.max(dropped, 0)) / PULL);
};

/** Strand heights approximate a logistic distribution. Its inverse maps coverage to a noise threshold */
const SPREAD = 0.1;

/** Measure distance along a strand in flight time so its pattern stretches as it accelerates */
const strandAt = (across: number, ran: number, time: number) => {
  'use gpu';
  const lane = across / STRAND;
  const run = ran - time;
  return perlin2d.sample(d.vec2f(lane, run * 2.6)) * 0.65 + perlin2d.sample(d.vec2f(lane * 0.31 + 7.1, run * 0.8)) * 0.45;
};

const aboveOf = (strand: number, cut: number) => {
  'use gpu';
  return std.smoothstep(cut - 0.1, cut + 0.1, strand);
};

const coverOf = (strand: number, thick: number) => {
  'use gpu';
  return aboveOf(strand, std.mix(0.3, -0.55, thick));
};

const droppedIn = (seconds: number) => {
  'use gpu';
  const t = std.max(seconds, 0);
  return std.min(LEAVES * t + 0.5 * PULL * t * t, WHOLE);
};

const thickOf = (flux: number) => {
  'use gpu';
  return std.smoothstep(0.4, 5, flux);
};

/** Limit launch speed on short drops so water stays near the riser */
const leavingOf = (flux: number, fallen: number) => {
  'use gpu';
  const speed = std.mix(LAUNCH[0], LAUNCH[1], thickOf(flux));
  const hugging = std.min(speed, (HUG * fallen) / std.sqrt((2 * fallen) / PULL));
  return std.mix(hugging, speed, std.smoothstep(SHORT[0], SHORT[1], fallen));
};

const styledOf = (drop: number) => {
  'use gpu';
  return 1 - std.smoothstep(STYLED[0], STYLED[1], drop);
};

const shortOf = (drop: number) => {
  'use gpu';
  return 1 - std.smoothstep(SHORT[0], SHORT[1], drop);
};

const brokenAt = (at: d.v2f, broke: number) => {
  'use gpu';
  return std.smoothstep(0.5 - SOFT, 0.5 + SOFT, broke + perlin2d.sample(at) * RAGGED);
};

/** Return lip, foot, outward flux and axis sign for both window columns and awake tiles. Zero flux means no fall */
export const groundFallsIn = (fluid: Fluid) => (place: d.v4i, side: number) => {
  'use gpu';
  const here = fluid.groundOf(place);
  const there = fluid.groundOf(fluid.placeBeside(place, side));
  if (here.x < 0 || there.x < 0 || here.y <= there.y) return d.vec4f();
  // Thin falls can drain the lip to a film and still carry flux
  const edge = edgeOf(here.xy, there.xy);
  if (edge.kind !== Edge.open) return d.vec4f();
  // A fall's lip and the drop under it lie in air, under both columns' ceilings
  if (std.min(here.z, there.z) <= here.y) return d.vec4f();
  const flux = fluid.sentFrom(place)[side];
  if (flux <= 0.05) return d.vec4f();
  return d.vec4f(edge.lip, edge.foot, flux, std.select(d.f32(-1), 1, (side & 1) === 0));
};

/** Stop at a raised bed or a drop in both ground and surface. A heap of landing water can still receive the fall */
export const reachesIn = (fluid: Fluid) => (column: d.v2i, side: number, foot: number) => {
  'use gpu';
  const way = std.select(d.i32(-1), 1, (side & 1) === 0);
  const out = std.select(d.vec2i(0, way), d.vec2i(way, 0), side < 2);
  let was = fluid.columnAt(column + out);
  for (let k = 2; k <= REACHES; k++) {
    const there = fluid.columnAt(column + out * k);
    if (there.x < 0 || was.x < 0) return d.f32(WHOLE);
    if (there.x > foot + LEVEL || (there.x < was.x - 0.5 && there.x + there.y < was.x + was.y - LEVEL)) return d.f32(k - 1);
    was = d.vec2f(there);
  }
  return d.f32(WHOLE);
};

/** Return horizontal launch speed and flight time. Cap the flight at the end of the receiving pool */
export const flightOf = (flux: number, lip: number, foot: number, cascade: boolean, reach: number) => {
  'use gpu';
  const styled = styledOf(lip - foot);
  const fallen = std.max(lip - THICKNESS[1] * 0.5 - foot + SINK * styled, 0.01);
  const ending = std.sqrt((2 * fallen) / PULL);
  const leaving = leavingOf(flux, fallen);
  const speed = std.select(leaving, std.mix(1 / ending, leaving, std.max(shortOf(lip - foot), styled)), cascade);
  return d.vec2f(std.min(speed, (reach - THROWN) / ending), ending);
};

/**
 * Orient strands around nearby pivots. A world-space pivot amplifies small changes in half-float drift
 * until adjacent pixels sample different strands. Blend across four offset lattices to hide seams
 */
export const runAt = (xz: d.v2f, drift: d.v2f, air: number, time: number) => {
  'use gpu';
  const swift = std.max(std.length(drift), 0.3);
  const way = drift / swift;
  const shown = std.clamp(air, 1e-6, 1 - 1e-3);
  const cut = SPREAD * std.log((1 - shown) / shown);
  const cell = xz / PIVOTS;
  const first = std.saturate((0.5 - std.abs(std.fract(cell) * 2 - 1)) * (HANDOVER / 2) + 0.5);
  const step = STRAND * 0.25;
  let broken = d.f32(0);
  let white = d.f32(0);
  let slope = d.f32(0);
  for (let x = 0; x < 2; x++) {
    for (let z = 0; z < 2; z++) {
      const share = std.select(1 - first.x, first.x, x === 0) * std.select(1 - first.y, first.y, z === 0);
      if (share > 0) {
        const shift = d.vec2f(x, z) * 0.5;
        const pivot = (std.floor(cell - shift) + 0.5 + shift) * PIVOTS;
        randf.seed2(pivot);
        const phase = d.vec2f(randf.sample(), randf.sample()) * 64;
        const from = xz - pivot;
        const across = std.dot(from, d.vec2f(-way.y, way.x)) + phase.x;
        const ran = std.dot(from, way) / swift + phase.y;
        const strand = strandAt(across, ran, time);
        broken += share * coverOf(strand, d.f32(0));
        if (air > 0) {
          // White strands break along their length where a second, shorter pattern dips, so sparse
          // air shows flecks and short tapering streaks; the two summed spread as one does
          const flecked = (strand + strandAt(across + 7.7, ran * 3, time * 3)) * std.sqrt(0.5);
          white += share * aboveOf(flecked, cut);
          if (RIDGED) slope += (share * (strandAt(across + step, ran, time) - strand)) / step;
        }
      }
    }
  }
  return d.vec3f(broken, white, slope * STRAND * ROUND);
};

const Seen = d.struct({ color: d.vec4f });

/**
 * The face bits hold the axis, direction, open sides and whether it is a cascade's step. Each end
 * holds the lip, foot, flux and direction of the fall it joins, or its own where that side stands
 * open. Its span is how far under the lip its tail and its front have fallen, and its reach how
 * far out from the lip it can land, as `reachOf` finds it.
 */
const Face = d.struct({
  column: d.vec2i,
  bits: d.u32,
  lip: d.f32,
  foot: d.f32,
  flux: d.f32,
  left: d.vec4f,
  right: d.vec4f,
  span: d.vec2f,
  reach: d.f32,
});
/**
 * Columns along a side of what the falls keep: the window's and a tile past each of its edges, where
 * a fall whose lip just left the window drains while its tile waits to wake.
 */
const KEEPS = VOLUME + 2 * SIDE;
/** A stopped fall holds for GROWS.grace before its tail leaves the lip */
const FLOW = { none: 0, running: 1, stopped: 2 } as const;
const LIP = { dry: 0, wet: 1 } as const;
/** Distinguish a lip that was wet before the window arrived from one that just got wet */
const WETTING = { never: 0, before: 1, at: 2 } as const;
const Kept = d.struct({
  column: d.vec2i,
  fall: d.vec4f,
  flow: d.u32,
  began: d.f32,
  ended: d.f32,
  lip: d.u32,
  wetting: d.u32,
  wetted: d.f32,
  dried: d.f32,
});
type Kept = d.Infer<typeof Kept>;
/** Unbounded span for a fall already flowing when it comes into view */
const SPANNED = d.vec2f(-WHOLE, WHOLE);
const Listing = d.struct({ fall: d.vec4f, span: d.vec2f });

const joins = (fall: d.v4f, beside: d.v4f) => {
  'use gpu';
  const off = std.abs(beside.xy - fall.xy);
  return beside.z > 0 && std.max(off.x, off.y) <= JOINS;
};

const outOf = (code: number) => {
  'use gpu';
  const sign = std.select(d.f32(1), -1, (code & 1) === 1);
  return std.select(d.vec3f(0, 0, sign), d.vec3f(sign, 0, 0), (code & 2) === 0);
};

const Sides = d.struct({ bits: d.u32, left: d.vec4f, right: d.vec4f });

/** The low two bits encode direction. Bits 2 and 3 mark unjoined ends */
const sidesOf = (onX: boolean, fall: d.v4f, left: d.v4f, right: d.v4f) => {
  'use gpu';
  const leftJoins = joins(fall, left);
  const rightJoins = joins(fall, right);
  const code = d.u32(!onX) * 2 + d.u32(!(fall.w > 0));
  const own = d.vec4f(fall.xyz, code);
  const bits = code + std.select(d.u32(4), 0, leftJoins) + std.select(d.u32(8), 0, rightJoins);
  return Sides({ bits, left: std.select(own, left, leftJoins), right: std.select(own, right, rightJoins) });
};

const GROUND = tgpu.const(d.f32, -1);
/**
 * The faces' draw, then how many faces the last listing left out, past `FACES`, and how many falls
 * it found, over open edges or draining from one, each listed or left out.
 */
const Draw = d.struct({
  vertexCount: d.u32,
  instanceCount: d.atomic(d.u32),
  firstVertex: d.u32,
  firstInstance: d.u32,
  lost: d.atomic(d.u32),
  open: d.atomic(d.u32),
});
/** Reset each frame before the listing counts faces and falls again */
const EMPTY_DRAW = { vertexCount: BLOCKS, instanceCount: 0, firstVertex: 0, firstInstance: 0, lost: 0, open: 0 };
const END = { none: 0, joined: 1, open: 2 } as const;
/** Prepare geometry and landing foam once per face for all its block vertices */
const Prepared = d.struct({
  edge: d.vec3f,
  bits: d.u32,
  fall: d.vec3f,
  lip: d.f32,
  top: d.f32,
  bottom: d.f32,
  flight: d.f32,
  speed: d.f32,
  thick: d.f32,
  foam: d.f32,
  shown: d.f32,
  speeds: d.vec2f,
  turns: d.vec2f,
});
const Plan = d.struct({ dispatch: d.vec3u, count: d.u32 });
const PREPARES = 64;

export function create(root: TgpuRoot, fluid: Fluid, time: TgpuUniform<d.F32>, shelter: (position: d.v3f) => number) {
  const faces = root.createBuffer(d.arrayOf(Face, FACES)).$usage('storage');
  const listed = faces.as('readonly');
  const listing = faces.as('mutable');
  const draws = root.createBuffer(Draw).$usage('storage', 'indirect');
  const counts = draws.as('mutable');
  const prepped = root.createBuffer(d.arrayOf(Prepared, FACES)).$usage('storage');
  const preparing = prepped.as('mutable');
  const prepared = prepped.as('readonly');
  const plan = root.createBuffer(Plan).$usage('storage', 'indirect');
  const planning = plan.as('mutable');
  const planned = plan.as('readonly');
  const counted = readback.create(root, draws, { bytes: true, hz: 2, decode: (bytes) => new Uint32Array(bytes.slice(0)) });
  const kept = root.createBuffer(d.arrayOf(Kept, KEEPS * KEEPS * 4)).$usage('storage');
  const keeping = kept.as('mutable');

  // Run foam once after the final open lip dries to clear the previous result
  let foaming = true;
  // Awake tiles start listing falls once their pipeline compiles
  let farListing = false;
  let farCompile: Promise<void> | undefined;

  const groundFall = groundFallsIn(fluid);
  /** Return lip, foot, flux and axis sign for the shelf on this side of a face */
  const shelfCrossing = (column: d.v2i, onX: boolean, floor: number, way: number) => {
    'use gpu';
    const step = std.select(d.vec2i(0, 1), d.vec2i(1, 0), onX);
    const from = std.select(column + step, column, way > 0);
    const to = std.select(column, column + step, way > 0);
    const below = fluid.columnAt(to);
    if (below.x < 0) return d.vec4f();
    const shelves = fluid.shelvesOf(from);
    for (let k = d.u32(0); k < shelves.y; k++) {
      const space = fluid.shelfAt(shelves.x + k);
      if (space.floor !== floor) continue;
      const flux = std.select(std.select(space.kept.w, space.kept.z, way > 0), std.select(space.kept.y, space.kept.x, way > 0), onX);
      if (flux <= 0.05) return d.vec4f();
      // It lands in the space past the face that holds its floor's height, the ground's or another;
      // with none, it steps up onto a higher floor
      let landing = std.select(d.vec2f(-1e9), d.vec2f(below.x + below.y, fluid.ceilingOf(to)), below.x <= floor);
      const under = fluid.shelvesOf(to);
      for (let n = d.u32(0); n < under.y; n++) {
        const there = fluid.shelfAt(under.x + n);
        if (there.floor <= floor && there.ceiling > floor) landing = d.vec2f(there.floor + there.water, there.ceiling);
      }
      const lip = space.floor + space.water;
      // The side is open, and a fall's lip and the drop under it lie in air, under both spaces' ceilings
      const edge = edgeOf(d.vec2f(floor, lip), d.vec2f(landing.x));
      if (landing.y <= floor || edge.kind !== Edge.open || std.min(space.ceiling, landing.y) <= lip) return d.vec4f();
      return d.vec4f(edge.lip, edge.foot, flux, way);
    }
    return d.vec4f();
  };

  /**
   * The fall out of a place's space on `floor`, the ground's for -1, across side `side`, as its lip,
   * foot, flux and way along the side's axis, or none, with flux 0. Past the window a space over the
   * ground's falls only onto an awake column, and in the window only onto the window's.
   */
  const fallOut = (place: d.v4i, side: number, floor: number) => {
    'use gpu';
    if (floor < 0) return groundFall(place, side);
    if (place.z === -1) {
      const onX = side < 2;
      const way = std.select(d.f32(-1), 1, (side & 1) === 0);
      const step = std.select(d.vec2i(0, 1), d.vec2i(1, 0), onX);
      return shelfCrossing(std.select(place.xy - step, place.xy, way > 0), onX, floor, way);
    }
    if (place.z < 0) return d.vec4f();
    const index = d.u32(place.z);
    const at = d.u32(place.w);
    for (let k = d.u32(1); k <= fluid.farSpacesOf(index, at); k++) {
      if (fluid.farFloorOf(index, at, k) === floor) return fluid.farFallOver(index, at, k, side);
    }
    return d.vec4f();
  };

  const keyOf = (column: d.v2i, side: number) => {
    'use gpu';
    const wrapped = ((column % KEEPS) + KEEPS) % KEEPS;
    return d.u32((wrapped.y * KEEPS + wrapped.x) * 4) + d.u32(side);
  };

  /** The fall out of a place's space on `floor` across side `side`, with the side in `w` as a face's bits hold it, or none, with flux 0 */
  const fallFrom = (place: d.v4i, side: number, floor: number) => {
    'use gpu';
    let fall = fallOut(place, side, floor);
    // A column past the window whose tile has yet to wake drains what it held as it left
    if (floor < 0 && place.z === -2) {
      const was = Kept(keeping.$[keyOf(place.xy, side)]);
      if (std.all(std.eq(was.column, place.xy))) fall = d.vec4f(was.fall);
    }
    return std.select(d.vec4f(), d.vec4f(fall.xyz, side), fall.z > 0);
  };

  /**
   * The fall whose lip ends where the lip of the fall out of `place` across side `out` ends towards
   * side `toward`: past it the same way, round the corner of its own column, or round the corner of
   * the column it falls beside, the first there; or none, with flux 0. Each takes this one by the
   * same rule, so a fall round a corner whose own end meets one past it the same way meets none.
   */
  const besideOf = (place: d.v4i, out: number, toward: number, floor: number) => {
    'use gpu';
    const past = fluid.placeBeside(place, toward);
    const ahead = fluid.placeBeside(place, out);
    const facing = fluid.placeBeside(past, out);
    // Check the straight continuation, the near corner, then the facing corner.
    // One call site keeps one copy of the crossing rule in the kernel
    let round = d.vec4f();
    for (let n = d.u32(0); n < 6; n++) {
      let at = d.vec4i(past);
      let across = out;
      if (n === 1) {
        at = d.vec4i(place);
        across = toward;
      } else if (n === 2) {
        at = d.vec4i(ahead);
        across = toward;
      } else if (n === 3) across = toward ^ 1;
      else if (n === 4) {
        at = d.vec4i(facing);
        across = out ^ 1;
      } else if (n === 5) {
        at = d.vec4i(facing);
        across = toward ^ 1;
      }
      const fall = fallFrom(at, across, floor);
      const found = fall.z > 0;
      if (n === 0) {
        if (found) return fall;
      } else if (n === 1) {
        if (found) round = d.vec4f(fall);
        else n = 2;
      } else if (n === 2) return std.select(round, d.vec4f(), found);
      else if (n < 5) {
        if (found) return d.vec4f();
      } else return fall;
    }
    return d.vec4f();
  };

  const reachOf = reachesIn(fluid);

  /**
   * Lists the fall out of a place's space on `floor` across side `side`, with the falls it joins at
   * its ends, and whether it is a cascade's step: a fall from the ground's space whose foot falls on.
   */
  const listFall = (place: d.v4i, side: number, floor: number, fall: d.v4f, span: d.v2f) => {
    'use gpu';
    const onX = side < 2;
    const step = std.select(d.vec2i(0, 1), d.vec2i(1, 0), onX);
    const right = std.select(3 - side, side + 2, onX);
    let leftFall = d.vec4f();
    let rightFall = d.vec4f();
    for (let end = d.u32(0); end < 2; end++) {
      const beside = besideOf(place, side, std.select(right ^ 1, right, end === 1), floor);
      if (end === 0) leftFall = d.vec4f(beside);
      else rightFall = d.vec4f(beside);
    }
    const sides = sidesOf(onX, fall, leftFall, rightFall);
    let cascade = d.u32(0);
    let reach = d.f32(WHOLE);
    if (floor < 0) {
      const foot = fluid.placeBeside(place, side);
      if (groundFall(foot, side).z > 0) cascade = CASCADE;
      if (place.z === -1) reach = reachOf(place.xy, side, fall.y);
    }
    std.atomicAdd(counts.$.open, 1);
    const slot = std.atomicAdd(counts.$.instanceCount, 1);
    if (slot >= FACES) {
      std.atomicSub(counts.$.instanceCount, 1);
      std.atomicAdd(counts.$.lost, 1);
      return;
    }
    const column = std.select(place.xy - step, place.xy, fall.w > 0);
    listing.$[slot] = Face({
      column,
      bits: sides.bits | cascade,
      lip: fall.x,
      foot: fall.y,
      flux: fall.z,
      left: sides.left,
      right: sides.right,
      span,
      reach,
    });
  };

  /** A brief dry interval preserves the wetting time so intermittent flow keeps one front */
  const lipped = (was: Kept, wet: boolean, at: number) => {
    'use gpu';
    let held = Kept(was);
    if (wet && was.lip === LIP.dry) {
      held.lip = LIP.wet;
      if (was.wetting === WETTING.never || at - was.dried >= GROWS.dry) {
        held.wetting = WETTING.at;
        held.wetted = at;
      }
    }
    if (!wet && was.lip === LIP.wet) {
      held.lip = LIP.dry;
      held.dried = at;
    }
    return held;
  };

  const fromDry = (kept: Kept, at: number) => {
    'use gpu';
    return kept.wetting === WETTING.never || (kept.wetting === WETTING.at && at - kept.wetted < GROWS.dry);
  };

  const same = (a: Kept, b: Kept) => {
    'use gpu';
    return (
      a.flow === b.flow &&
      a.began === b.began &&
      a.ended === b.ended &&
      a.lip === b.lip &&
      a.wetting === b.wetting &&
      a.wetted === b.wetted &&
      a.dried === b.dried &&
      std.all(std.eq(a.fall, b.fall))
    );
  };

  /** Retain the tail after flow stops until it passes the foot */
  const drained = (was: Kept) => {
    'use gpu';
    const at = time.$;
    let held = Kept(was);
    if (was.flow === FLOW.running) {
      held.flow = FLOW.stopped;
      held.ended = at;
    }
    if (droppedIn(at - held.ended - GROWS.grace) >= was.fall.x - was.fall.y + GROWS.soft + GROWS.ragged) {
      held.flow = FLOW.none;
      held.fall = d.vec4f();
    }
    return held;
  };

  const drainedSpan = (held: Kept) => {
    'use gpu';
    const at = time.$;
    return d.vec2f(std.select(-WHOLE, droppedIn(at - held.ended - GROWS.grace), at - held.ended > GROWS.grace), droppedIn(at - held.began));
  };

  /**
   * A column of the ring past the window's edges: the fall it held as it left drains as a stopped
   * one does, unless its awake tile already lists it
   */
  const leftFalls = (place: d.v4i, side: number) => {
    'use gpu';
    const key = keyOf(place.xy, side);
    const was = Kept(keeping.$[key]);
    if (std.any(std.ne(was.column, place.xy)) || was.flow === FLOW.none) return;
    if (fallOut(place, side, GROUND.$).z > 0) return;
    const held = drained(was);
    if (!same(held, was)) keeping.$[key] = Kept(held);
    if (held.flow === FLOW.stopped) listFall(place, side, GROUND.$, held.fall, drainedSpan(held));
  };

  /** A fall on a newly wet lip advances its front from the top. On an already wet lip it appears at full length */
  const groundFalls = (place: d.v4i, side: number, fall: d.v4f) => {
    'use gpu';
    const key = keyOf(place.xy, side);
    let listing = Listing({ fall: d.vec4f(), span: d.vec2f() });
    const ground = fluid.groundOf(place);
    const wet = ground.y - ground.x > WET;
    const at = time.$;
    let was = Kept(keeping.$[key]);
    const fresh = std.any(std.ne(was.column, place.xy));
    // A column new to the window counts its lip as long wet or long dry, as it stands
    if (fresh) {
      was = Kept({
        column: place.xy,
        fall: d.vec4f(),
        flow: FLOW.none,
        began: 0,
        ended: 0,
        lip: std.select(d.u32(LIP.dry), LIP.wet, wet),
        wetting: std.select(d.u32(WETTING.never), WETTING.before, wet),
        wetted: 0,
        dried: 0,
      });
    }
    let held = lipped(was, wet, at);
    if (fall.z > 0) {
      if (was.flow === FLOW.none || (was.flow === FLOW.stopped && at - was.ended >= GROWS.grace))
        held.began = std.select(at - AGES, at, fromDry(held, at));
      held.flow = FLOW.running;
      held.fall = d.vec4f(fall);
      listing = Listing({ fall: d.vec4f(fall), span: d.vec2f(-WHOLE, droppedIn(at - held.began)) });
    } else if (was.flow !== FLOW.none) {
      const left = drained(was);
      held.flow = left.flow;
      held.ended = left.ended;
      held.fall = d.vec4f(left.fall);
      if (left.flow === FLOW.stopped) listing = Listing({ fall: d.vec4f(left.fall), span: drainedSpan(left) });
    }
    if (fresh || !same(held, was)) keeping.$[key] = Kept(held);
    return listing;
  };

  /** Drain the outer ring before window-edge faces read their saved neighbours */
  const listLeft = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      const side = id.z;
      const column = d.vec2i(id.xy) + fluid.cornerOf() - SIDE;
      const local = column - fluid.cornerOf();
      if (std.all(std.ge(local, d.vec2i())) && std.all(std.lt(local, d.vec2i(VOLUME)))) return;
      leftFalls(fluid.placeAt(column), side);
    }),
  });

  /**
   * Lists the falls out of the window's columns, from the ground's space, 0, and the others, a
   * thread to a column's side, each through the one call of `fallOut` and `listFall`.
   */
  const list = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      const side = id.z;
      const column = d.vec2i(id.xy) + fluid.cornerOf();
      const place = d.vec4i(column, -1, 0);
      const shelves = fluid.shelvesOf(column);
      for (let k = d.u32(0); k <= shelves.y; k++) {
        let floor = GROUND.$;
        if (k > 0) floor = fluid.shelfAt(shelves.x + k - 1).floor;
        let fall = fallOut(place, side, floor);
        let span = d.vec2f(SPANNED);
        if (k === 0) {
          const ground = groundFalls(place, side, fall);
          fall = d.vec4f(ground.fall);
          span = d.vec2f(ground.span);
        }
        if (fall.z > 0) listFall(place, side, floor, fall, span);
      }
    }),
  });

  const listFar = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [SIDE * SIDE], in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex } })(
      ({ wid, lid }) => {
        'use gpu';
        const tile = fluid.farTileOf(wid.x);
        if (tile.z === 0) return;
        const place = d.vec4i(tile.xy * SIDE + d.vec2i(lid & (SIDE - 1), lid >>> 4), wid.x, lid);
        const spaces = fluid.farSpacesOf(wid.x, lid);
        for (let side = d.u32(0); side < 4; side++) {
          for (let k = d.u32(0); k <= spaces; k++) {
            const floor = std.select(fluid.farFloorOf(wid.x, lid, k), GROUND.$, k === 0);
            const fall = fallOut(place, side, floor);
            if (fall.z > 0) listFall(place, side, floor, fall, SPANNED);
          }
        }
      },
    ),
  });

  const planPrepare = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      const count = std.atomicLoad(counts.$.instanceCount);
      planning.$ = Plan({ dispatch: d.vec3u(std.intdiv(count + PREPARES - 1, PREPARES), 1, 1), count });
    }),
  });

  /** Average neighbouring launch speeds, lip heights and flux so joined faces step together */
  const prepare = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [PREPARES], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= planned.$.count) return;
      const face = listed.$[id.x];
      const way = face.bits & 3;
      const onX = way < 2;
      const out = outOf(way);
      const along = d.vec3f(-out.z, 0, out.x);
      const cell = d.vec2f(face.column);
      const edge = std.select(d.vec3f(cell.x + 0.5, 0, cell.y + 1), d.vec3f(cell.x + 1, 0, cell.y + 0.5), onX);
      const cascade = (face.bits & CASCADE) !== 0;

      const leftShare = d.f32((face.bits & 4) === 0);
      const rightShare = d.f32((face.bits & 8) === 0);
      const own = flightOf(face.flux, face.lip, face.foot, cascade, face.reach);
      const leftSpeed = flightOf(face.left.z, face.left.x, face.left.y, cascade, face.reach).x;
      const rightSpeed = flightOf(face.right.z, face.right.x, face.right.y, cascade, face.reach).x;
      const joined = 1 + leftShare + rightShare;
      const speed = (own.x + leftSpeed * leftShare + rightSpeed * rightShare) / joined;
      const flux = (face.flux + face.left.z * leftShare + face.right.z * rightShare) / joined;
      const lip = (face.lip + face.left.x * leftShare + face.right.x * rightShare) / joined;
      const flight = flightOf(flux, lip, (face.foot + face.left.y * leftShare + face.right.y * rightShare) / joined, cascade, face.reach).y;

      const slab = std.mix(SLAB[0], SLAB[1], thickOf(flux)) * std.smoothstep(0, SLAB_RISES, face.lip - face.foot);
      const landing = edge + out * (speed * own.y + 0.5);
      preparing.$[id.x] = Prepared({
        edge,
        bits: face.bits,
        fall: d.vec3f(face.lip, face.foot, face.flux),
        lip,
        top: face.lip - std.max(face.span.x, 0),
        bottom: std.max(face.foot - SUNK, face.lip - face.span.y),
        flight,
        speed,
        thick: std.select(slab, snapped(slab), slab > SNAP),
        foam: fluid.foamAt(d.vec2i(std.floor(landing.xz))),
        shown: std.smoothstep(0.05, 0.5, face.flux),
        speeds: d.vec2f(0.5 * (speed + leftSpeed), 0.5 * (speed + rightSpeed)),
        turns: d.vec2f(std.dot(outOf(d.u32(face.left.w)), along) * leftShare, std.dot(outOf(d.u32(face.right.w)), along) * rightShare),
      });
    }),
  });

  const Blocked = d.struct({
    position: d.vec4f,
    near: d.vec3f,
    normal: d.vec3f,
    out: d.vec3f,
    low: d.vec3f,
    high: d.vec3f,
    fall: d.vec3f,
    foam: d.f32,
    shown: d.f32,
    turning: d.u32,
    end: d.i32,
  });

  /** Split the trajectory into equal time intervals. Extend joined ends around corners to close gaps in the sheet */
  const blockCorner = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    const nothing = Blocked({
      position: NOWHERE,
      near: d.vec3f(),
      normal: d.vec3f(0, 1, 0),
      out: d.vec3f(),
      low: d.vec3f(),
      high: d.vec3f(),
      fall: d.vec3f(),
      foam: 0,
      shown: 0,
      turning: 0,
      end: 0,
    });
    const face = prepared.$[instanceIndex];
    const top = face.top;
    const bottom = face.bottom;
    if (top - bottom < 0.02) return nothing;

    const out = outOf(face.bits & 3);
    const along = d.vec3f(-out.z, 0, out.x);
    const leftJoins = (face.bits & 4) === 0;
    const rightJoins = (face.bits & 8) === 0;
    const speed = face.speed;
    const thick = face.thick;
    const step = std.intdiv(vertexIndex, BLOCK);
    const k = d.f32(step);

    const from = (face.flight * k) / STEPS;
    const to = (face.flight * (k + 1)) / STEPS;
    const high = std.select(std.min(snapped(face.lip - 0.5 * PULL * from * from), top), top, step === 0);
    const low = std.select(std.max(snapped(face.lip - 0.5 * PULL * to * to), bottom), bottom, step === STEPS - 1);
    if (high - low < 0.005) return nothing;

    // At an outer corner the step extends to the neighbouring trajectory. At an inner corner it ends at the joint
    const leftEnd = -0.5 - std.select(0, snapped(outAt(face.speeds.x, face.fall.x - low)) + thick, face.turns.x < -0.5);
    const rightEnd = 0.5 + std.select(0, snapped(outAt(face.speeds.y, face.fall.x - low)) + thick, face.turns.y > 0.5);
    const near = snapped(speed * from);
    const far = snapped(speed * to) + thick;
    const leftJoined = std.select(d.f32(0), OVERLAP, leftJoins);
    const rightJoined = std.select(d.f32(0), OVERLAP, rightJoins);
    const under = std.select(d.f32(OVERLAP), 0, step === STEPS - 1);
    const a = face.edge + along * (leftEnd - leftJoined) + out * near + d.vec3f(0, low - under, 0);
    const b = face.edge + along * (rightEnd + rightJoined) + out * far + d.vec3f(0, high, 0);
    const box = boxCornerOf(std.min(a, b), std.max(a, b), vertexIndex % BLOCK);
    // Use unsnapped thickness for shading so consecutive steps have the same optical depth
    const leftOn = std.select(d.f32(0), RUNS_ON, leftJoins && std.abs(face.turns.x) < 0.5);
    const rightOn = std.select(d.f32(0), RUNS_ON, rightJoins && std.abs(face.turns.y) < 0.5);
    const seenA = face.edge + along * (leftEnd - leftOn) + out * (far - thick - speed * (to - from)) + d.vec3f(0, bottom, 0);
    const seenB = face.edge + along * (rightEnd + rightOn) + out * far + d.vec3f(0, top, 0);
    const view = cameras.current.$;
    // After the lip, top faces and open ends shade as parts of the falling sheet
    const turning = box.normal.y > 0.5 && step > 0;
    const side = std.dot(box.normal, along);
    const end = std.abs(side) > 0.5;
    return Blocked({
      position: view.viewProjection * d.vec4f(box.position, 1),
      near: box.position - view.position,
      normal: std.select(box.normal, out, turning || end),
      out,
      low: std.min(seenA, seenB),
      high: std.max(seenA, seenB),
      fall: face.fall,
      foam: face.foam,
      shown: face.shown,
      turning: d.u32(turning),
      end: std.select(
        END.none,
        d.i32(std.sign(side)) * std.select(d.i32(END.joined), END.open, std.select(!rightJoins, !leftJoins, side < 0)),
        end,
      ),
    });
  };

  /** Continue strand coordinates around exposed ends of the sheet */
  const streakAt = (block: d.Infer<typeof Blocked>, at: d.v3f) => {
    'use gpu';
    const along = d.vec2f(-block.out.z, block.out.x);
    const across = std.dot(at.xz, along) + std.select(0, std.dot(at.xz, block.out.xz), block.end !== END.none);
    return d.vec2f(across / STREAKING.across, (at.y + time.$ * STREAKING.runs) / STREAKING.along);
  };

  /** Shade the nearest block using the ray length through the curtain and aeration at the landing */
  const blockShade = (block: d.Infer<typeof Blocked>) => {
    'use gpu';
    const ray = std.normalize(block.near);
    const hit = block.near + cameras.current.$.position;
    // A step top turns downward, so sample its shading from the front edge
    const front = std.select(block.low, block.high, std.gt(block.out, d.vec3f()));
    const at = std.select(hit, hit + block.out * std.dot(front - hit, block.out), block.turning !== 0);
    const toward = std.select(block.low, block.high, std.gt(ray, d.vec3f()));
    const exits = std.select((toward - at) / ray, d.vec3f(1e9), std.lt(std.abs(ray), d.vec3f(1e-5)));
    const through = std.max(std.min(std.min(exits.x, exits.y), exits.z), 0);

    const lip = block.fall.x;
    const foot = block.fall.y;
    const flux = block.fall.z;
    const fallen = lip - at.y;
    const styled = styledOf(lip - foot);

    const lane = streakAt(block, at);
    const streak = perlin2d.sample(lane);
    const open = d.f32(std.abs(block.end) === END.open);
    const along = d.vec3f(-block.out.z, 0, block.out.x);
    // An open end turns partly to its side, so it shades as the edge of the sheet rather than its front
    let normal = std.normalize(block.normal + along * (std.sign(d.f32(block.end)) * open * EDGE.turns));
    if (std.abs(std.dot(normal, block.out)) > 0.5 && block.turning === 0 && block.end === END.none) {
      const beside = perlin2d.sample(lane + d.vec2f(0.1, 0));
      normal = std.normalize(normal + d.vec3f(-normal.z, 0, normal.x) * (((beside - streak) / 0.1) * STREAKING.round));
    }
    const streaked = std.mix(BETWEEN, 1, std.smoothstep(-0.35, 0.35, streak));
    const curtain = styled * std.sqrt(1 - shortOf(lip - foot));

    // Only open ends need finer strand coverage
    let edge = d.f32(1);
    if (open > 0) edge = std.mix(EDGE.thins, 1, std.smoothstep(-0.3, 0.3, perlin2d.sample(d.vec2f(lane.x * EDGE.fine, lane.y))));
    let strands = d.f32(0);
    if (curtain > 0) strands = std.smoothstep(-0.25, 0.6, perlin2d.sample(d.vec2f(lane.x * CURTAIN.wide + 5.3, lane.y * 1.5)));
    const stair = std.max(
      AIRS * aerationOf(flux, fallen) * std.smoothstep(0, BREAKS_UP, fallen) * thickOf(flux),
      STRANDS * (1 - shortOf(lip - foot)),
    );
    // A fall in a stair's style whitens as a stair's step does; a taller one breaks up as it falls
    let whitened = stair;
    if (styled < 1) whitened = std.mix(std.mix(GLASSY, 1, brokenAt(lane, (fallen - 0.3) / (BREAKUP - 0.3))), stair, styled);
    const hits = std.max(
      std.max(block.foam, aerationOf(flux, lip - foot) * (1 - styled)),
      SPLASH * curtain * std.smoothstep(POURS[0], POURS[1], flux),
    );
    let landing = d.f32(0);
    if (hits > 0 && at.y - foot < LANDING) {
      const splashes = LANDING * (0.65 + 0.35 * perlin2d.sample(d.vec2f(lane.x * 1.5, time.$ * 0.8)));
      landing = (1 - std.smoothstep(0, splashes, at.y - foot)) * hits;
    }
    const white =
      std.saturate(std.max(std.max(whitened * streaked, CURTAIN.white * curtain * std.max(strands, CURTAIN.aired)), landing)) *
      std.mix(1, edge, 0.5);
    const across = std.dot(block.high - block.low, std.abs(block.out));
    const body = std.mix(std.mix(SHALLOW, DEEP, std.saturate(std.min(through, across) / 5)), FROTH, white);
    const material = materials.glossy(
      body,
      std.max(std.mix(std.mix(CHURNED, GLOSSY, curtain), BROKEN, white), d.f32(block.turning) * BROKEN),
    );
    material.occlusion = shelter(hit + normal * 0.5);

    // A tall fall's foot thins into the water it lands in, raggedly along its streaks, at most
    // `frays` × 1.5 up from it
    const frays = FRAYS * (1 - styled);
    let fading = d.f32(1);
    if (frays > 0 && at.y - foot < frays * 1.5)
      fading = std.smoothstep(0, frays, at.y - foot - frays * 0.5 * perlin2d.sample(d.vec2f(lane.x, time.$ * 1.7)));
    const opacity =
      std.max(std.max(1 - std.exp(-through * (CLEAR + AIRED * white)), white * 0.9), COVERS * curtain * std.mix(0.55, 1, strands)) *
      fading *
      edge;
    return Seen({ color: shading.shadeClear(material, shading.pointAt(hit, normal), opacity) * block.shown });
  };

  const later = () => (farCompile ??= listFar.initAsync().then(() => void (farListing = true)));

  const blocked = {
    Vertex: Blocked,
    at: blockCorner,
    invariant: true,
    primitive: { cullMode: 'back' },
    draw: (pass: TgpuRenderPass) => pass.drawIndirect(draws),
  } as const;

  return {
    /** Write depth first so overlapping blocks shade each pixel once */
    nearest: passes.drawing({
      ...blocked,
      label: 'fall depths',
      pixelOf: () => {
        'use gpu';
        return Seen({ color: d.vec4f() });
      },
      color: passes.shaded,
      writeMask: 0,
    }),
    /** The equal-depth pass shades only the nearest block over the composited water */
    blocks: passes.drawing({
      ...blocked,
      label: 'fall blocks',
      pixelOf: blockShade,
      color: passes.shaded,
      translucent: true,
      depthStencil: { depthWriteEnabled: false, depthCompare: 'equal' },
    }),
    /** Prepare falls and surface quads after updating landing foam */
    record(frame: Frame) {
      draws.write(EMPTY_DRAW);
      const pass = frame.encoder.beginComputePass();
      listLeft.with(pass).dispatchWorkgroups(KEEPS / 8, KEEPS / 8, 4);
      list.with(pass).dispatchWorkgroups(VOLUME / 8, VOLUME / 8, 4);
      if (fluid.awakeCount > 0) {
        if (farListing) listFar.with(pass).dispatchWorkgroups(fluid.awakeCount);
        else later().catch(() => {});
      }

      const open = (counted.latest?.[5] ?? 1) > 0;
      if (open || foaming) fluid.recordFoam(pass);
      foaming = open;

      planPrepare.with(pass).dispatchWorkgroups(1);
      prepare.with(pass).dispatchWorkgroupsIndirect(plan);
      fluid.recordQuads(pass);
      pass.end();
      counted.capture(frame);
    },
    get counts() {
      const words = counted.latest;
      return { listed: words?.[1] ?? 0, lost: words?.[4] ?? 0, open: words?.[5] ?? 0 };
    },
    initAsync: () =>
      Promise.all([listLeft.initAsync(), list.initAsync(), planPrepare.initAsync(), prepare.initAsync()]).then(() => undefined),
    later,
    destroy() {
      for (const made of [faces, draws, kept, prepped, plan, counted]) made.destroy();
    },
  };
}
