import { cameras, materials, passes, shading, type Frame } from '@typegpu/kit';
import { perlin2d, perlin3d, randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRenderPass, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { SIDE } from './bricks.ts';
import { VOLUME } from './cells.ts';
import { cornerOf } from './faces.ts';
import { DEEP, FROTH, SHALLOW, type Fluid } from './fluid.ts';

/** A surface this much over its neighbour's falls to it as an upright sheet; nearer, the two join. */
export const FALL = 0.5;
/** How fast falling water gathers speed, in cells a second each second, and how fast it leaves the lip. */
const PULL = 25;
const LEAVES = 1.2;
/** Streaks this many cells across. */
const STRAND = 0.14;
/** Running water's streaks turn about pivots this many cells apart, as `runAt` lays them. */
const PIVOTS = 8;
const NOWHERE = d.vec4f(0, 0, 2, 1);
/**
 * A fall with body leaves its lip this fast, in cells a second, and is this thick, thin water to
 * thick; its sheet starts `LEAD` seconds of flight before the lip and bends down in `SEGMENTS`.
 */
const LAUNCH = [1, 3.2] as const;
/**
 * Of a face's bits: its fall is a cascade's step, one whose foot falls on over another lip. Its
 * sheet runs a cell out onto that lip as it falls, closed and without the foam where a fall lands,
 * so a stair's steps run on as one film.
 */
const CASCADE = 16;
const THICKNESS = [0.05, 0.2] as const;
const LEAD = 0.08;
const SEGMENTS = 12;
/** A fall's sheet: its front and its back, each three quads across a segment, then what it lands on. */
const PART = SEGMENTS * 3 * 6;
/** At most this many faces of the window fall at once. */
const FACES = 4096;
/** Strands stand out of the sheet this much of their width, and the sheet's sides fan out this much a cell fallen. */
const ROUND = 0.35;
const FAN = 0.05;
/** A sheet thins to an edge over this much of its width where no fall stands beside. */
const EDGE = 0.15;
/** Falls side by side the same way whose lips and feet lie this near join into one curtain. */
const JOINS = 2;
/**
 * The foam where a fall lands rises from a fall this forceful, its flux times its drop squared,
 * to this high and this far out at a fall this forceful, in cells.
 */
const FOAM = { from: 1.5, full: 16, tall: 0.2, out: 1.6 } as const;

/**
 * Running water's streaks: strands `STRAND` cells across whatever the drop, `across` in cells,
 * running with `ran`, the seconds the water has run to here, so they stretch as it speeds up.
 * Thin water (`thick` 0) shows broken strands, thick water (1) a closed sheet. From 0 to 1.
 */
const streakAt = (across: number, ran: number, thick: number, time: number) => {
  'use gpu';
  return coverOf(strandAt(across, ran, time), thick);
};

/** How far the strands at `across` stand out, from about -1 to 1, as `streakAt` reads them. */
const strandAt = (across: number, ran: number, time: number) => {
  'use gpu';
  const lane = across / STRAND;
  const run = ran - time;
  return perlin2d.sample(d.vec2f(lane, run * 2.6)) * 0.65 + perlin2d.sample(d.vec2f(lane * 0.31 + 7.1, run * 0.8)) * 0.45;
};

/** How much strands standing out `strand` cover, thin water (`thick` 0) to thick (1). */
const coverOf = (strand: number, thick: number) => {
  'use gpu';
  const cut = std.mix(0.3, -0.55, thick);
  return std.smoothstep(cut - 0.1, cut + 0.1, strand);
};

/** The seconds water has fallen to `dropped` cells under a lip. */
const ranOf = (dropped: number) => {
  'use gpu';
  return (std.sqrt(LEAVES * LEAVES + 2 * PULL * std.max(dropped, 0)) - LEAVES) / PULL;
};

/** How thick water flowing over a face this fast, in cells a second, falls: 0 thin, 1 a closed sheet. */
const thickOf = (flux: number) => {
  'use gpu';
  return std.smoothstep(0.4, 5, flux);
};

/**
 * A point of a fall's sheet: its normal, how much it covers what lies behind, how white and how
 * rough it is, and how much of it is there at all, reflections included.
 */
const Sheet = d.struct({ normal: d.vec3f, cover: d.f32, white: d.f32, rough: d.f32, shown: d.f32 });

/**
 * A fall's sheet with body at `world`, where its surface turns `normal` out, falling `out`, `across`
 * cells along its lip, from its lip to its foot with `flux` crossing it, in cells a second: strands
 * round in section that catch the light on their own, a core that whitens as it falls and a foot
 * that breaks up. A `closed` sheet, a cascade's step, runs whole to its foot, where the next step
 * takes it on.
 */
const bodyAt = (world: d.v3f, normal: d.v3f, out: d.v3f, across: number, lip: number, foot: number, flux: number, closed: number, time: number) => {
  'use gpu';
  const along = d.vec3f(-out.z, 0, out.x);
  const dropped = lip - world.y;
  const ran = ranOf(dropped);
  const thick = std.max(thickOf(flux), closed);
  const strand = strandAt(across, ran, time);
  const fine = strandAt(across * 2.3 + 11.3, ran * 1.6, time);
  // Strands are round: their slope across tilts the surface
  const step = STRAND * 0.25;
  const slope = (strandAt(across + step, ran, time) - strand) / step;
  const tilted = std.normalize(normal - along * (slope * STRAND * ROUND));
  const strands = std.max(coverOf(strand, std.mix(0.15, 0.55, thick)), coverOf(fine, 0.1) * 0.85);
  // Thin water is its strands over a wet film; thick water closes, and both break up over the foot
  const whole = 1 - std.smoothstep(0.05, std.mix(0.25, 0.9, thick), dropped);
  const breaking = std.max(std.smoothstep(0.15, 0.7, world.y - foot), closed);
  const film = std.mix(0.08, 0.25, thick);
  const sheet = std.max(std.mix(film + strands * (1 - film), 1, thick * breaking), whole * std.mix(0.6, 1, thick));
  // Inside it, seen through the strands along the ray, a slower, wider and duller layer slides
  const ray = std.normalize(world - cameras.current.$.position);
  const inner = world + ray * (std.mix(0.05, 0.25, thick) / std.max(-std.dot(ray, normal), 0.25));
  const core = coverOf(strandAt((across + std.dot(inner - world, along)) * 0.55 + 23.7, ranOf(lip - inner.y), time * 0.7), std.mix(0.25, 0.75, thick)) * std.mix(0.45, 0.85, thick);
  const cover = std.max(std.mix(strands, sheet, breaking), core * breaking);
  // It whitens as it falls and gathers air, brightest along a strand's crest, and where it lands
  const aired = std.smoothstep(0, 2.5, dropped);
  const crest = std.saturate(strand * 0.6 + 0.6);
  const landing = 1 - breaking;
  const white = std.saturate(std.max(strands * std.mix(0.55, 1, aired) * crest, core * 0.5 * (0.4 + 0.6 * aired)) + thick * aired * 0.3 * crest + landing * 0.7);
  // Between strands lies wet rock under a film, not a pane of water
  return Sheet({ normal: tilted, cover, white, rough: std.mix(0.12, 0.75, white), shown: std.smoothstep(0, 0.35, cover) });
};

/** How strong the foam where a fall lands is, from 0 to 1, from the fall's flux times its drop squared. */
const strengthOf = (force: number) => {
  'use gpu';
  const x = std.saturate((force - FOAM.from) / (FOAM.full - FOAM.from));
  return ((x * x) / (x + 0.1)) * 1.1;
};

/** The boiling foam where a fall `force` strong lands, at `world`: from about -1 to 1, there above 0. */
const frothAt = (world: d.v3f, force: number, time: number) => {
  'use gpu';
  const boiling = world * 2.6 + d.vec3f(time * 0.15, -time * 0.9, time * 0.2);
  const froth = perlin3d.sample(boiling) + perlin3d.sample(boiling * 2.3 + 7.7) * 0.4;
  return froth + std.mix(-1.5, 0.55, std.smoothstep(0, 0.45, strengthOf(force)));
};

/**
 * The foam where a fall `force` strong lands, at `world`, its surface turned `normal` out: soft,
 * turned by its own lumps, whiter the stronger the fall.
 */
const moundAt = (world: d.v3f, normal: d.v3f, force: number, time: number) => {
  'use gpu';
  const boiling = world * 3.4 + d.vec3f(0, -time * 1.1, 0);
  const h = 0.15;
  const here = perlin3d.sample(boiling);
  const slope = d.vec3f(perlin3d.sample(boiling + d.vec3f(h, 0, 0)), perlin3d.sample(boiling + d.vec3f(0, h, 0)), perlin3d.sample(boiling + d.vec3f(0, 0, h))) - here;
  // Foam is soft: lit mostly from above, turned by its own lumps
  const lumpy = std.normalize(normal * 0.45 + d.vec3f(0, 0.8, 0) - slope * (0.9 / h) * 0.12);
  const white = std.mix(0.6, 0.95, strengthOf(force)) * (0.9 + 0.2 * here);
  return Sheet({ normal: lumpy, cover: 1, white: std.saturate(white), rough: 0.9, shown: 1 });
};

/**
 * Streaks on water running over a slope, `drift` its speed in cells a second, laid along the flow
 * with the falls' strands so the two read as the same water: from 0 to 1.
 *
 * The strands turn with the flow about a pivot at most `PIVOTS` × 0.45 cells away, never the
 * world's origin: turned about a far one, the least turn of the drift from one pixel to the next,
 * as its half floats round it, moves them many strands across, and running water speckles. Four
 * lattices of pivots `PIVOTS` apart, offset half that, each lay the strands over a patch about
 * their pivots, from a phase of their own, and hand over across bands an eighth of it wide.
 */
export const runAt = (xz: d.v2f, drift: d.v2f, deep: number, time: number) => {
  'use gpu';
  const swift = std.max(std.length(drift), 0.3);
  const way = drift / swift;
  const thick = std.smoothstep(0.1, 1, deep);
  const cell = xz / PIVOTS;
  // The first lattice's share along x and z: none at its seams, all across the middle of its patches
  const first = std.saturate((0.5 - std.abs(std.fract(cell) * 2 - 1)) * 4 + 0.5);
  let streak = d.f32(0);
  for (let x = 0; x < 2; x++) {
    for (let z = 0; z < 2; z++) {
      const share = std.select(1 - first.x, first.x, x === 0) * std.select(1 - first.y, first.y, z === 0);
      if (share > 0) {
        const shift = d.vec2f(d.f32(x), d.f32(z)) * 0.5;
        const pivot = (std.floor(cell - shift) + 0.5 + shift) * PIVOTS;
        randf.seed2(pivot);
        const phase = d.vec2f(randf.sample(), randf.sample()) * 64;
        const from = xz - pivot;
        streak += share * streakAt(std.dot(from, d.vec2f(-way.y, way.x)) + phase.x, std.dot(from, way) / swift + phase.y, thick, time);
      }
    }
  }
  return streak;
};

const Seen = d.struct({ color: d.vec4f });
/** A corner of a fall, as the water's `Wave` is, and how far along its lip it lies, in cells, the same where two falls join. */
const Sheeted = d.struct({ position: d.vec4f, near: d.vec3f, normal: d.vec3f, deep: d.f32, drift: d.vec2f, tag: d.f32, across: d.f32 });

/**
 * The face bits hold the axis, direction, open sides and whether it is a cascade's step. Each end
 * holds the lip, foot, flux and direction of the fall it joins, or its own where that side stands open.
 */
const Face = d.struct({ column: d.vec2i, bits: d.u32, lip: d.f32, foot: d.f32, flux: d.f32, left: d.vec4f, right: d.vec4f });

/** Whether a fall `beside` the end of a fall `fall` joins it into one curtain: one from about as high to about as low. */
const joins = (fall: d.v4f, beside: d.v4f) => {
  'use gpu';
  const off = std.abs(beside.xy - fall.xy);
  return beside.z > 0 && std.max(off.x, off.y) <= JOINS;
};

/** The way a fall runs out from its lip, by its axis and way as a face's bits hold them. */
const outOf = (code: number) => {
  'use gpu';
  const sign = std.select(d.f32(1), d.f32(-1), (code & 1) === 1);
  return std.select(d.vec3f(0, 0, sign), d.vec3f(sign, 0, 0), (code & 2) === 0);
};

// Sheets encode directions as -1 to -4, foam as -5 to -8, a cascade's steps as -9 to -12.
const fallAt = (world: d.v3f, normal: d.v3f, tag: number, across: number, lip: number, foot: number, flux: number, time: number) => {
  'use gpu';
  const code = d.u32(-tag - 0.5);
  if (code >= 8) return bodyAt(world, normal, outOf(code - 8), across, lip, foot, flux, d.f32(1), time);
  if (code >= 4) return moundAt(world, normal, -flux, time);
  return bodyAt(world, normal, outOf(code), across, lip, foot, flux, d.f32(0), time);
};

/** Whether a fall's tag is the foam where it lands. */
const foamOf = (tag: number) => {
  'use gpu';
  return tag < -4.5 && tag > -8.5;
};

const Sides = d.struct({ bits: d.u32, left: d.vec4f, right: d.vec4f });

/**
 * A listed face's bits and the falls it joins, from its fall and the falls at its left and right
 * ends, each with its axis and way in `w`.
 */
const sidesOf = (onX: boolean, fall: d.v4f, left: d.v4f, right: d.v4f) => {
  'use gpu';
  const leftJoins = joins(fall, left);
  const rightJoins = joins(fall, right);
  const code = d.u32(std.select(2, 0, onX)) + d.u32(std.select(1, 0, fall.w > 0));
  const own = d.vec4f(fall.xyz, d.f32(code));
  const bits = code + std.select(d.u32(4), d.u32(0), leftJoins) + std.select(d.u32(8), d.u32(0), rightJoins);
  return Sides({ bits, left: std.select(own, left, leftJoins), right: std.select(own, right, rightJoins) });
};
/** The floor a face's bits give the ground's space, under every other. */
const GROUND = tgpu.const(d.f32, -1);
const Draw = d.struct({ vertexCount: d.u32, instanceCount: d.atomic(d.u32), firstVertex: d.u32, firstInstance: d.u32 });

/**
 * Creates the falls: on each face between two columns of the window where the lower's surface
 * stands more than `FALL` under the higher's ground and the water crosses to it, a sheet from its
 * lip to the lower surface, arcing out with body, and the foam where it lands, over what lies behind.
 */
export function create(root: TgpuRoot, fluid: Fluid, time: TgpuUniform<d.F32>) {
  const faces = root.createBuffer(d.arrayOf(Face, FACES)).$usage('storage');
  const listed = faces.as('readonly');
  const listing = faces.as('mutable');
  const draws = root.createBuffer(Draw).$usage('storage', 'indirect');
  const counts = draws.as('mutable');

  /**
   * The fall out of a place's ground space across side `side`, where its fluids' top stands over the
   * ground space's past it, as its lip, foot, flux and way along the side's axis (1 towards +, -1
   * towards -), or none, with flux 0. The window's columns and the awake tiles' fall by the same rule.
   */
  const groundFall = (place: d.v4i, side: number) => {
    'use gpu';
    const here = fluid.groundOf(place);
    const there = fluid.groundOf(fluid.placeBeside(place, side));
    if (here.x < 0 || there.x < 0 || here.y <= there.y) return d.vec4f();
    // A thin fall drains its lip to a film, so what crosses tells a fall rather than what stands there;
    // water lands more than `FALL` under the higher's ground, or the two are one body, sloping
    if (here.x - there.y <= FALL) return d.vec4f();
    // A fall's lip and the drop under it lie in air, under both columns' ceilings
    if (std.min(here.z, there.z) <= here.y) return d.vec4f();
    const flux = fluid.sentFrom(place)[side];
    if (flux <= 0.05) return d.vec4f();
    return d.vec4f(here.y, there.y, flux, std.select(d.f32(-1), d.f32(1), (side & 1) === 0));
  };

  /**
   * The fall over a column's face towards +x or +z from its space on `floor`, `way` 1, or back
   * across it from the space on `floor` of the column past it, `way` -1, onto the space the water
   * lands in under its floor: its lip, foot, flux and way, or none, with flux 0.
   */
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
      let landing = std.select(d.vec2f(-1e9, -1e9), d.vec2f(below.x + below.y + below.z, fluid.ceilingOf(to)), below.x <= floor);
      const under = fluid.shelvesOf(to);
      for (let n = d.u32(0); n < under.y; n++) {
        const there = fluid.shelfAt(under.x + n);
        if (there.floor <= floor && there.ceiling > floor) landing = d.vec2f(there.floor + there.water, there.ceiling);
      }
      const lip = space.floor + space.water;
      // It lands more than `FALL` under its floor, or the two are one body; and a fall's lip and the
      // drop under it lie in air, under both spaces' ceilings
      if (landing.y <= floor || floor - landing.x <= FALL || std.min(space.ceiling, landing.y) <= lip) return d.vec4f();
      return d.vec4f(lip, landing.x, flux, way);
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
      const way = std.select(d.f32(-1), d.f32(1), (side & 1) === 0);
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
  /** The fall out of a place's space on `floor` across side `side`, with the side in `w` as a face's bits hold it, or none, with flux 0. */
  const fallFrom = (place: d.v4i, side: number, floor: number) => {
    'use gpu';
    const fall = fallOut(place, side, floor);
    return std.select(d.vec4f(), d.vec4f(fall.xyz, d.f32(side)), fall.z > 0);
  };
  /**
   * The fall whose lip ends where the lip of the fall out of `place` across side `out` ends towards
   * side `toward`: past it the same way, round the corner of its own column, or round the corner of
   * the column it falls beside; or none, with flux 0.
   */
  const besideOf = (place: d.v4i, out: number, toward: number, floor: number) => {
    'use gpu';
    const past = fluid.placeBeside(place, toward);
    const straight = fallFrom(past, out, floor);
    if (straight.z > 0) return straight;
    const round = fallFrom(place, toward, floor);
    if (round.z > 0) return round;
    return fallFrom(fluid.placeBeside(past, out), toward ^ 1, floor);
  };

  /**
   * Lists the fall out of a place's space on `floor` across side `side`, with the falls it joins at
   * its ends, and whether it is a cascade's step: a fall from the ground's space whose foot falls on.
   */
  const listFall = (place: d.v4i, side: number, floor: number, fall: d.v4f) => {
    'use gpu';
    const onX = side < 2;
    const step = std.select(d.vec2i(0, 1), d.vec2i(1, 0), onX);
    // The side to its right, looking the way it falls
    const right = std.select(3 - side, side + 2, onX);
    const sides = sidesOf(onX, fall, besideOf(place, side, right ^ 1, floor), besideOf(place, side, right, floor));
    let cascade = d.u32(0);
    if (floor < 0) {
      const foot = fluid.placeBeside(place, side);
      for (let on = 0; on < 4; on++) if (groundFall(foot, on).z > 0) cascade = CASCADE;
    }
    const slot = std.atomicAdd(counts.$.instanceCount, 1);
    if (slot >= FACES) {
      std.atomicSub(counts.$.instanceCount, 1);
      return;
    }
    const column = std.select(place.xy - step, place.xy, fall.w > 0);
    listing.$[slot] = Face({ column, bits: sides.bits | cascade, lip: fall.x, foot: fall.y, flux: fall.z, left: sides.left, right: sides.right });
  };

  /** Lists the falls out of the window's columns, from the ground's space, 0, and the others, a thread to a column's side. */
  const list = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8, 1], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      const side = id.z;
      const column = d.vec2i(id.xy) + fluid.cornerOf();
      const place = d.vec4i(column, -1, 0);
      const shelves = fluid.shelvesOf(column);
      for (let k = d.u32(0); k <= shelves.y; k++) {
        const floor = std.select(fluid.shelfAt(shelves.x + std.max(k, 1) - 1).floor, GROUND.$, k === 0);
        const fall = fallOut(place, side, floor);
        if (fall.z > 0) listFall(place, side, floor, fall);
      }
    }),
  });

  /** Lists the falls out of the awake tiles' columns as `list` lists the window's, a workgroup to a tile. */
  const listFar = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [SIDE * SIDE], in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex } })(({ wid, lid }) => {
      'use gpu';
      const tile = fluid.farTileOf(wid.x);
      if (tile.z === 0) return;
      const place = d.vec4i(tile.xy * SIDE + d.vec2i(d.i32(lid & (SIDE - 1)), d.i32(lid >>> 4)), d.i32(wid.x), d.i32(lid));
      const spaces = fluid.farSpacesOf(wid.x, lid);
      for (let side = d.u32(0); side < 4; side++) {
        for (let k = d.u32(0); k <= spaces; k++) {
          const floor = std.select(fluid.farFloorOf(wid.x, lid, k), GROUND.$, k === 0);
          const fall = fallOut(place, side, floor);
          if (fall.z > 0) listFall(place, side, floor, fall);
        }
      }
    }),
  });

  /**
   * A corner of a fall's sheet with body, its front, back, then the foam where it lands: water
   * leaves the lip at a speed its flux sets and falls in an arc, a slab its flux thick, the sides
   * fanning out where no fall stands beside.
   */
  const bodyCorner = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    const nothing = Sheeted({ position: NOWHERE, near: d.vec3f(), normal: d.vec3f(0, 1, 0), deep: 0, drift: d.vec2f(), tag: 0, across: 0 });
    const face = listed.$[instanceIndex];
    const part = std.intdiv(vertexIndex, PART);
    const local = vertexIndex % PART;
    const quad = std.intdiv(local, 6);
    // A cascade's step runs whole across its riser, as the water down a stair does
    const cascade = (face.bits & CASCADE) !== 0;
    const leftEnds = (face.bits & 4) !== 0;
    const rightEnds = (face.bits & 8) !== 0;
    const leftOpen = leftEnds && !cascade;
    const rightOpen = rightEnds && !cascade;
    const way = face.bits & 3;
    const onX = way < 2;
    const out = outOf(way);
    const along = d.vec3f(-out.z, 0, out.x);
    const cell = d.vec2f(face.column);
    const edge = std.select(d.vec3f(cell.x + 0.5, 0, cell.y + 1), d.vec3f(cell.x + 1, 0, cell.y + 0.5), onX);
    const corner = cornerOf(local);
    const view = cameras.current.$;
    if (part === 2) {
      // The foam where it lands: a ridge along the foot, six steps around and six across, that
      // runs on into the foam of a fall beside it the same way and ends only where none stands
      if (cascade || strengthOf(face.flux * (face.lip - face.foot) * (face.lip - face.foot)) === 0) return nothing;
      const across = std.intdiv(quad, 6) + d.u32(corner.x);
      const leftJoins = !leftOpen;
      const rightJoins = !rightOpen;
      const ends = (face.lip - face.foot) * FAN + 0.2;
      const from = -0.5 - std.select(ends, d.f32(0), leftJoins);
      const to = 0.5 + std.select(ends, d.f32(0), rightJoins);
      const lateral = std.mix(from, to, d.f32(across) / 6);
      // Towards a joined side it takes on half that fall's, so the two meet
      const rightward = lateral > 0;
      const meets = std.select(d.f32(0), 0.5 * std.smoothstep(0, 0.5, std.min(std.abs(lateral), 0.5)), std.select(leftJoins, rightJoins, rightward));
      const there = std.mix(d.vec3f(face.lip, face.foot, face.flux), std.select(face.left.xyz, face.right.xyz, rightward), meets);
      const force = there.z * (there.x - there.y) * (there.x - there.y);
      const lands = std.sqrt((2 * std.max(there.x - THICKNESS[1] * 0.5 - there.y, 0.01)) / PULL);
      const landed = edge + out * (std.mix(LAUNCH[0], LAUNCH[1], thickOf(there.z)) * lands) + along * lateral + d.vec3f(0, there.y, 0);
      // It boils: its height wavers along it and in time, and it ends where no fall stands beside
      const tapers = std.smoothstep(0, ends + 0.3, std.min(std.select(lateral - from, d.f32(9), leftJoins), std.select(to - lateral, d.f32(9), rightJoins)));
      const lump = perlin3d.sample(d.vec3f(landed.x * 1.4, time.$ * 0.5, landed.z * 1.4));
      const tall = FOAM.tall * strengthOf(force) * tapers * (0.75 + 0.5 * lump);
      const angle = ((d.f32(quad % 6) + corner.y) / 6) * 3.14159265;
      const round = d.vec2f(-std.cos(angle), std.sin(angle));
      const reach = tall * FOAM.out;
      const world = landed + out * (round.x * reach + reach * 0.25) + d.vec3f(0, round.y * tall - 0.02, 0);
      return Sheeted({
        position: view.viewProjection * d.vec4f(world, 1),
        near: world - view.position,
        normal: std.normalize(out * (round.x / std.max(reach, 1e-3)) + d.vec3f(0, round.y / std.max(tall, 1e-3), 0)),
        deep: -force,
        drift: d.vec2f(there.x - world.y, world.y - there.y),
        tag: -5 - d.f32(way),
        across: 0,
      });
    }
    const k = (d.f32(quad % SEGMENTS) + corner.y) / SEGMENTS;
    // Front and back, each wound to face out, three quads across: an open side thins to an edge
    const front = part === 0;
    const step = std.intdiv(quad, SEGMENTS) + d.u32(corner.x);
    const at = std.select(3 - step, step, front);
    const spans = d.vec4f(-0.5, std.select(d.f32(-1 / 6), -0.5 + EDGE, leftOpen), std.select(d.f32(1 / 6), 0.5 - EDGE, rightOpen), 0.5);
    // Across its width the fall turns into the falls it joins, halfway at each side, so a run of
    // them is one curtain with one arc and one edge
    const lateral = spans[at];
    const beside = std.select(face.left, face.right, lateral > 0);
    const fall = std.mix(d.vec3f(face.lip, face.foot, face.flux), beside.xyz, std.abs(lateral));
    // and towards the way the fall it joins runs out, so the two turn a corner of the lip together
    const turned = outOf(d.u32(beside.w));
    const outward = std.normalize(std.mix(out, turned, std.abs(lateral)));
    const thick = thickOf(fall.z);
    const halfway = std.mix(THICKNESS[0], THICKNESS[1], thick) * 0.5 * std.mix(1, 0.7, k);
    const fallen = std.max(fall.x - THICKNESS[1] * 0.5 - fall.y, 0.01);
    const ending = std.sqrt((2 * fallen) / PULL);
    // A cascade's step runs a cell out as it falls, onto the next step's lip
    const speed = std.select(std.mix(LAUNCH[0], LAUNCH[1], thick), 1 / ending, cascade);
    const flight = k * (ending + LEAD);
    const t = flight - LEAD;
    const middle = outward * (speed * t) + d.vec3f(0, fall.x - halfway - 0.5 * PULL * std.max(t, 0) * t, 0);
    const bend = std.normalize(d.vec2f(PULL * t, speed));
    const normal = outward * bend.x + d.vec3f(0, bend.y, 0);
    // Where no fall stands beside, the side fans out and wavers
    const fan = (fall.x - middle.y) * FAN * (0.6 + 0.8 * perlin2d.sample(d.vec2f(k * 3 + cell.x * 0.37, cell.y * 0.41)));
    // A cascade's step reaches a cell past its open ends, round a stair's turn onto the steps beside it
    const reaches = std.select(d.f32(0), d.f32(1), cascade);
    const fanned = std.select(d.f32(0), -fan, at === 0 && leftOpen) + std.select(d.f32(0), fan, at === 3 && rightOpen) -
      std.select(d.f32(0), reaches, at === 0 && leftEnds) + std.select(d.f32(0), reaches, at === 3 && rightEnds);
    const thinned = (at === 0 && leftOpen) || (at === 3 && rightOpen);
    const half = std.select(halfway, d.f32(0), thinned);
    const world = edge + middle + along * (lateral + fanned) + normal * std.select(-half, half, front);
    // Along the lip as this fall's and the joined one's run, halfway between at the end they share
    const lip = edge + along * (lateral + fanned);
    const across = std.mix(std.dot(lip, along), std.dot(lip, d.vec3f(-turned.z, 0, turned.x)), std.abs(lateral));
    return Sheeted({
      position: view.viewProjection * d.vec4f(world, 1),
      near: world - view.position,
      normal: normal * std.select(d.f32(-1), d.f32(1), front),
      deep: fall.z,
      drift: d.vec2f(fall.x - world.y, world.y - fall.y),
      tag: std.select(d.f32(-1), d.f32(-9), cascade) - d.f32(way),
      across,
    });
  };

  /**
   * A pixel of a fall, premultiplied by how much of what lies behind it it covers: its lip and foot
   * ride about the point in its drift and its flux in its depth. A thin or short fall fades in, so
   * one its water crosses only now and then does not blink.
   */
  const shadedAt = (wave: d.Infer<typeof Sheeted>) => {
    'use gpu';
    const at = wave.near + cameras.current.$.position;
    const lip = at.y + wave.drift.x;
    const foot = at.y - wave.drift.y;
    const sheet = fallAt(at, wave.normal, wave.tag, wave.across, lip, foot, wave.deep, time.$);
    const body = std.mix(std.mix(SHALLOW, DEEP, std.saturate(wave.deep / 5)), FROTH, sheet.white);
    const color = shading.shadeClear(materials.glossy(body, sheet.rough), shading.pointAt(at, sheet.normal), sheet.cover);
    const faded = std.select(std.smoothstep(0.05, 0.5, wave.deep) * std.smoothstep(FALL, FALL * 2, lip - foot), d.f32(1), foamOf(wave.tag));
    return Seen({ color: color * (sheet.shown * faded) });
  };

  // The foam where a fall lands shows only where it boils up
  const cutout = (wave: d.Infer<typeof Sheeted>) => {
    'use gpu';
    if (!foamOf(wave.tag)) return false;
    return frothAt(wave.near + cameras.current.$.position, -wave.deep, time.$) < 0;
  };
  const drawn = { Vertex: Sheeted, at: bodyCorner, cutout, invariant: true, primitive: { cullMode: 'back' }, draw: (pass: TgpuRenderPass) => pass.drawIndirect(draws) } as const;

  return {
    /** The depth of the nearest fall at each pixel, drawn before `bodies`, which shows only that one. */
    nearest: passes.drawing({
      ...drawn,
      label: 'fall depths',
      pixelOf: () => {
        'use gpu';
        return Seen({ color: d.vec4f() });
      },
      color: passes.shaded,
      writeMask: 0,
    }),
    /**
     * The falls, as `record` last listed them, a translucent layer over the land and the water
     * behind them: the nearest at each pixel alone, so sheets behind one another show as one.
     */
    bodies: passes.drawing({
      ...drawn,
      label: 'fall bodies',
      pixelOf: shadedAt,
      color: passes.shaded,
      translucent: true,
      depthStencil: { depthWriteEnabled: false, depthCompare: 'equal' },
    }),
    /** Lists the faces water falls over for `bodies`. */
    record(frame: Frame) {
      draws.write({ vertexCount: PART * 3, instanceCount: 0, firstVertex: 0, firstInstance: 0 });
      const pass = frame.encoder.beginComputePass();
      list.with(pass).dispatchWorkgroups(VOLUME / 8, VOLUME / 8, 4);
      if (fluid.awakeCount > 0) listFar.with(pass).dispatchWorkgroups(fluid.awakeCount);
      pass.end();
    },
    initAsync: () => Promise.all([list.initAsync(), listFar.initAsync()]).then(() => undefined),
    destroy() {
      for (const made of [faces, draws]) made.destroy();
    },
  };
}
