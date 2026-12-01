import { cameras, materials, passes, readback, shading, type Frame } from '@typegpu/kit';
import { perlin2d, perlin3d, randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRenderPass, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { SIDE } from './bricks.ts';
import { VOLUME } from './cells.ts';
import { cornerOf } from './faces.ts';
import { aerationOf, Edge, edgeOf } from './edges.ts';
import { DEEP, FROTH, SHALLOW, WET, type Fluid } from './fluid.ts';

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
 * Out of a drop shorter than `SHORT` cells it reaches out no further than `HUG` of its drop.
 */
const LAUNCH = [1, 3.2] as const;
const SHORT = [1.2, 1.8] as const;
const HUG = 0.3;
/**
 * Out of a short drop, water whitens with air as `aerationOf` says; clear, it slips over the lip
 * as a film covering `glass` of what lies behind, its streaks still `alive` white and a bright
 * line where it breaks over the lip. A short drop's open ends fray out along its strands over
 * `fray` of a cell, whatever its flux.
 */
const SLIPS = { glass: [0.14, 0.36], alive: 0.22, fray: 0.45 } as const;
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
 * A new fall's front and a stopped fall's tail run down from its lip as the water does, their
 * edges softened over `soft` cells and ragged along the strands by up to `ragged` cells; a fall
 * that stops for less than `grace` seconds holds on at its lip. Only water reaching a lip dry for
 * `dry` seconds or more starts a front; one that comes later is whole at once. A fall's span that
 * has run past any drop is `WHOLE` cells.
 */
const GROWS = { soft: 0.5, ragged: 0.35, grace: 0.3, dry: 1 } as const;
const WHOLE = 1e4;

/**
 * How far running water's strands stand out at `across`, from about -1 to 1: strands `STRAND` cells
 * across whatever the drop, `across` in cells, running with `ran`, the seconds the water has run to
 * here, so they stretch as it speeds up.
 */
const strandAt = (across: number, ran: number, time: number) => {
  'use gpu';
  const lane = across / STRAND;
  const run = ran - time;
  return perlin2d.sample(d.vec2f(lane, run * 2.6)) * 0.65 + perlin2d.sample(d.vec2f(lane * 0.31 + 7.1, run * 0.8)) * 0.45;
};

/**
 * `strandAt` where a sheet turns a corner of its lip into another's: the strands at `across` and,
 * `turn.y` of the way, those `turn.x` cells along, as the other sheet lays them, so the two meet as
 * one; blended so they stand out as much as either.
 */
const turnedAt = (across: number, turn: d.v2f, ran: number, time: number) => {
  'use gpu';
  const own = strandAt(across, ran, time);
  if (turn.y <= 0) return own;
  const share = turn.y;
  return (own * (1 - share) + strandAt(across + turn.x, ran, time) * share) / std.sqrt((1 - share) * (1 - share) + share * share);
};

/** How much strands standing out `strand` cover, thin water (`thick` 0) to thick (1). */
const coverOf = (strand: number, thick: number) => {
  'use gpu';
  return aboveOf(strand, std.mix(0.3, -0.55, thick));
};

/** How much a strand standing out `strand` shows over `cut`, softened over a fifth of a strand's height. */
const aboveOf = (strand: number, cut: number) => {
  'use gpu';
  return std.smoothstep(cut - 0.1, cut + 0.1, strand);
};

/**
 * Strands stand out about as a logistic of this scale spreads, so the cut a share of them stands
 * over is this times the log of the odds against it.
 */
const SPREAD = 0.1;

/** The seconds water has fallen to `dropped` cells under a lip. */
const ranOf = (dropped: number) => {
  'use gpu';
  return (std.sqrt(LEAVES * LEAVES + 2 * PULL * std.max(dropped, 0)) - LEAVES) / PULL;
};

/** How far under a lip water falls in `seconds`, as `ranOf` takes it back. */
const droppedIn = (seconds: number) => {
  'use gpu';
  const t = std.max(seconds, 0);
  return std.min(LEAVES * t + 0.5 * PULL * t * t, WHOLE);
};

/** How thick water flowing over a face this fast, in cells a second, falls: 0 thin, 1 a closed sheet. */
const thickOf = (flux: number) => {
  'use gpu';
  return std.smoothstep(0.4, 5, flux);
};

/**
 * How fast a fall with `flux` crossing its lip leaves it, in cells a second, falling `fallen` cells:
 * faster the thicker it is, but over a short drop slow enough to land within `HUG` of the drop out,
 * so a step's water runs down its riser.
 */
const leavingOf = (flux: number, fallen: number) => {
  'use gpu';
  const speed = std.mix(LAUNCH[0], LAUNCH[1], thickOf(flux));
  const hugging = std.min(speed, (HUG * fallen) / std.sqrt((2 * fallen) / PULL));
  return std.mix(hugging, speed, std.smoothstep(SHORT[0], SHORT[1], fallen));
};

/**
 * How calm a fall `drop` cells tall with `flux` crossing it is, from 0 to 1: thin water over a
 * short drop slips over its lip clear and lands without foam.
 */
const calmOf = (flux: number, drop: number) => {
  'use gpu';
  return shortOf(drop) * (1 - aerationOf(flux, drop));
};

/** How short a drop of `drop` cells is, from 0 at `SHORT[1]` and over to 1 under `SHORT[0]`. */
const shortOf = (drop: number) => {
  'use gpu';
  return 1 - std.smoothstep(SHORT[0], SHORT[1], drop);
};

/**
 * The force of the foam where a fall `drop` cells tall with `flux` crossing it lands: its flux
 * times its drop squared, none out of a short drop, which slips into the water under it.
 */
const forceOf = (flux: number, drop: number) => {
  'use gpu';
  return flux * drop * drop * (1 - shortOf(drop));
};

/**
 * A point of a fall's sheet: its normal, how much it covers what lies behind, how white and how
 * rough it is, and how much of it is there at all, reflections included.
 */
const Sheet = d.struct({ normal: d.vec3f, cover: d.f32, white: d.f32, rough: d.f32, shown: d.f32 });

/** How strong the foam where a fall lands is, from 0 to 1, from the fall's flux times its drop squared. */
const strengthOf = (force: number) => {
  'use gpu';
  const x = std.saturate((force - FOAM.from) / (FOAM.full - FOAM.from));
  return ((x * x) / (x + 0.1)) * 1.1;
};

/**
 * A fall's sheet with body at `world`, where its surface turns `normal` out, falling `out`, `across`
 * cells along its lip, from its lip to its foot with `flux` crossing it, in cells a second: strands
 * round in section that catch the light on their own, a core that whitens as it falls and a foot
 * that breaks up. A `closed` sheet, a cascade's step, runs whole to its foot, where the next step
 * takes it on. `end` runs from 0 at an open end of its lip to 1 a cell in, or past it.
 */
const bodyAt = (world: d.v3f, normal: d.v3f, out: d.v3f, across: number, turn: d.v2f, lip: number, foot: number, flux: number, closed: number, end: number, time: number) => {
  'use gpu';
  const along = d.vec3f(-out.z, 0, out.x);
  const dropped = lip - world.y;
  const ran = ranOf(dropped);
  // Over a short drop thin water slips over the lip clear, a tall cascade's step closes whatever its flux
  const short = shortOf(lip - foot);
  const calm = calmOf(flux, lip - foot);
  const thick = std.max(thickOf(flux), closed * (1 - short));
  const strand = turnedAt(across, turn, ran, time);
  const fine = turnedAt(across * 2.3 + 11.3, d.vec2f(turn.x * 2.3, turn.y), ran * 1.6, time);
  // Strands are round: their slope across tilts the surface
  const step = STRAND * 0.25;
  const slope = (turnedAt(across + step, turn, ran, time) - strand) / step;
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
  const core = coverOf(turnedAt((across + std.dot(inner - world, along)) * 0.55 + 23.7, d.vec2f(turn.x * 0.55, turn.y), ranOf(lip - inner.y), time * 0.7), std.mix(0.25, 0.75, thick)) * std.mix(0.45, 0.85, thick);
  // A fall too weak to foam where it lands sinks into the pool over its last stretch, strand by strand
  const foamless = (1 - std.saturate(strengthOf(forceOf(flux, lip - foot)) * 4)) * (1 - closed);
  const sinks = std.mix(1, std.smoothstep(0, 0.35, world.y - foot - 0.2 * std.saturate(strand * 0.5 + 0.5)), foamless);
  const fray = std.mix(1, std.smoothstep(0.05, 0.75, end + 0.3 * strand), short);
  // Calm water stays alive: a bright line where it breaks over the lip, faint streaks running down
  const breaks = 1 - std.smoothstep(0.03, 0.14, dropped);
  const glass = std.max(std.mix(SLIPS.glass[0], SLIPS.glass[1], strands), breaks * 0.75);
  const cover = std.mix(std.max(std.mix(strands, sheet, breaking), core * breaking), glass, calm) * sinks * fray;
  // It whitens as it falls and gathers air, brightest along a strand's crest, and where it lands
  const aired = std.smoothstep(0, 2.5, dropped);
  const crest = std.saturate(strand * 0.6 + 0.6);
  const landing = (1 - breaking) * (1 - 0.6 * short);
  const white = std.saturate(std.max(strands * std.mix(0.55, 1, aired) * crest, core * 0.5 * (0.4 + 0.6 * aired)) + thick * aired * 0.3 * crest + landing * 0.7);
  const alive = SLIPS.alive + 0.3 * strands * crest + 0.6 * breaks;
  const whiter = std.mix(white, alive, calm);
  // Between strands lies wet rock under a film, not a pane of water
  return Sheet({ normal: tilted, cover, white: whiter, rough: std.mix(std.mix(0.12, 0.75, whiter), 0.06, calm), shown: std.smoothstep(0, 0.35, cover) });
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
 * with the falls' strands so the two read as the same water: how much thin water's broken strands
 * cover, how much of the surface strands white with `air` cover, about `air` of it, broken into
 * flecks and short streaks while it is sparse, and how far
 * their round sections tilt the surface across the flow, towards `(-drift.y, drift.x)`, as a
 * fall's do.
 *
 * The strands turn with the flow about a pivot at most `PIVOTS` × 0.45 cells away, never the
 * world's origin: turned about a far one, the least turn of the drift from one pixel to the next,
 * as its half floats round it, moves them many strands across, and running water speckles. Four
 * lattices of pivots `PIVOTS` apart, offset half that, each lay the strands over a patch about
 * their pivots, from a phase of their own, and hand over across bands an eighth of it wide.
 */
export const runAt = (xz: d.v2f, drift: d.v2f, air: number, time: number) => {
  'use gpu';
  const swift = std.max(std.length(drift), 0.3);
  const way = drift / swift;
  const shown = std.clamp(air, 1e-3, 1 - 1e-3);
  const cut = SPREAD * std.log((1 - shown) / shown);
  const cell = xz / PIVOTS;
  // The first lattice's share along x and z: none at its seams, all across the middle of its patches
  const first = std.saturate((0.5 - std.abs(std.fract(cell) * 2 - 1)) * 4 + 0.5);
  const step = STRAND * 0.25;
  let broken = d.f32(0);
  let white = d.f32(0);
  let slope = d.f32(0);
  for (let x = 0; x < 2; x++) {
    for (let z = 0; z < 2; z++) {
      const share = std.select(1 - first.x, first.x, x === 0) * std.select(1 - first.y, first.y, z === 0);
      if (share > 0) {
        const shift = d.vec2f(d.f32(x), d.f32(z)) * 0.5;
        const pivot = (std.floor(cell - shift) + 0.5 + shift) * PIVOTS;
        randf.seed2(pivot);
        const phase = d.vec2f(randf.sample(), randf.sample()) * 64;
        const from = xz - pivot;
        const across = std.dot(from, d.vec2f(-way.y, way.x)) + phase.x;
        const ran = std.dot(from, way) / swift + phase.y;
        const strand = strandAt(across, ran, time);
        broken += share * coverOf(strand, d.f32(0));
        // White strands break along their length where a second, shorter pattern dips, so sparse
        // air shows flecks and short tapering streaks; the two summed spread as one does
        const flecked = (strand + strandAt(across + 7.7, ran * 3, time * 3)) * std.sqrt(0.5);
        white += share * aboveOf(flecked, cut);
        slope += (share * (strandAt(across + step, ran, time) - strand)) / step;
      }
    }
  }
  return d.vec3f(broken, white, slope * STRAND * ROUND);
};

const Seen = d.struct({ color: d.vec4f });
/**
 * A corner of a fall, as the water's `Wave` is, how far along its lip it lies, in cells, and where
 * its lip turns a corner into another fall's, how far along that one's lip it lies past this one's
 * and how much that one's strands show. Where its lip turns an inner corner, `clip` is how far it
 * lies on its own side of the corner's diagonal, left and right, under 0 in the other fall's.
 */
const Sheeted = d.struct({ position: d.vec4f, near: d.vec3f, normal: d.vec3f, deep: d.f32, drift: d.vec2f, tag: d.f32, across: d.f32, turn: d.vec2f, clip: d.vec2f, span: d.vec2f, end: d.f32 });

/**
 * The face bits hold the axis, direction, open sides and whether it is a cascade's step. Each end
 * holds the lip, foot, flux and direction of the fall it joins, or its own where that side stands
 * open. Its span is how far under the lip its tail and its front have fallen.
 */
const Face = d.struct({ column: d.vec2i, bits: d.u32, lip: d.f32, foot: d.f32, flux: d.f32, left: d.vec4f, right: d.vec4f, span: d.vec2f });
/**
 * Columns along a side of what the falls keep: the window's and a tile past each of its edges, where
 * a fall whose lip just left the window drains while its tile waits to wake.
 */
const KEEPS = VOLUME + 2 * SIDE;
/**
 * What a face of the window's ground last fell, by its column and side: the column, when its fall
 * began and when it stopped, before it began while it runs, and the fall as `fallOut` gives it,
 * flux 0 once none falls there; then when its lip last got wet after standing dry and when it last
 * dried, each far in the future while it stands the other way.
 */
const Kept = d.struct({ column: d.vec2i, began: d.f32, ended: d.f32, fall: d.vec4f, wetted: d.f32, dried: d.f32 });
/** A fall's span from its first frame on: no tail, and a front past any drop. */
const SPANNED = d.vec2f(-WHOLE, WHOLE);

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
const fallAt = (world: d.v3f, normal: d.v3f, tag: number, across: number, turn: d.v2f, lip: number, foot: number, flux: number, end: number, time: number) => {
  'use gpu';
  const code = d.u32(-tag - 0.5);
  if (code >= 8) return bodyAt(world, normal, outOf(code - 8), across, turn, lip, foot, flux, d.f32(1), end, time);
  if (code >= 4) return moundAt(world, normal, -flux, time);
  return bodyAt(world, normal, outOf(code), across, turn, lip, foot, flux, d.f32(0), end, time);
};

/**
 * How far a point `from` a fall's lip, running `out`, lies on its side of the diagonals of the
 * inner corners its lip turns at its left and right ends into falls running `left` and `right`,
 * under 0 past one, or 1 at an end that turns no inner corner.
 */
const clipOf = (from: d.v3f, out: d.v3f, left: d.v3f, right: d.v3f) => {
  'use gpu';
  const along = d.vec3f(-out.z, 0, out.x);
  return d.vec2f(
    std.select(d.f32(1), std.dot(from + along * 0.5, along - out), std.dot(left, along) > 0.5),
    std.select(d.f32(1), -std.dot(from - along * 0.5, along + out), std.dot(right, along) < -0.5),
  );
};

/**
 * How much of a fall shows at a pixel, between the tail and the front its span holds, their edges
 * ragged along its strands; all of it once its front has run past its foot.
 */
const spannedOf = (wave: d.Infer<typeof Sheeted>) => {
  'use gpu';
  if (wave.span.x <= -WHOLE * 0.99 && wave.span.y >= WHOLE * 0.99) return d.f32(1);
  const dropped = wave.drift.x;
  const ragged = perlin2d.sample(d.vec2f(wave.across / STRAND, 7.3)) * GROWS.ragged;
  return std.smoothstep(wave.span.y, wave.span.y - GROWS.soft, dropped + ragged) * std.smoothstep(wave.span.x, wave.span.x + GROWS.soft, dropped - ragged);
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
/**
 * The faces' draw, then how many faces the last listing left out, past `FACES`, and how many falls
 * it found, over open edges or draining from one, each listed or left out.
 */
const Draw = d.struct({ vertexCount: d.u32, instanceCount: d.atomic(d.u32), firstVertex: d.u32, firstInstance: d.u32, lost: d.atomic(d.u32), open: d.atomic(d.u32) });

/**
 * Creates the falls: on each open side between two columns of the window, as `edgeOf` finds it,
 * where the water crosses, a sheet from its lip to its foot, arcing out with body, and the foam
 * where it lands, over what lies behind.
 */
export function create(root: TgpuRoot, fluid: Fluid, time: TgpuUniform<d.F32>) {
  const faces = root.createBuffer(d.arrayOf(Face, FACES)).$usage('storage');
  const listed = faces.as('readonly');
  const listing = faces.as('mutable');
  const draws = root.createBuffer(Draw).$usage('storage', 'indirect');
  const counts = draws.as('mutable');
  // How many faces were listed and left out, read back twice a second for the stats
  const counted = readback.create(root, draws, { bytes: true, hz: 2, decode: (bytes) => new Uint32Array(bytes.slice(0)) });
  const kept = root.createBuffer(d.arrayOf(Kept, KEEPS * KEEPS * 4)).$usage('storage');
  const keeping = kept.as('mutable');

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
    // A thin fall drains its lip to a film, so what crosses tells a fall rather than what stands there
    const edge = edgeOf(here.xy, there.xy);
    if (edge.kind !== Edge.open) return d.vec4f();
    // A fall's lip and the drop under it lie in air, under both columns' ceilings
    if (std.min(here.z, there.z) <= here.y) return d.vec4f();
    const flux = fluid.sentFrom(place)[side];
    if (flux <= 0.05) return d.vec4f();
    return d.vec4f(edge.lip, edge.foot, flux, std.select(d.f32(-1), d.f32(1), (side & 1) === 0));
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
  /** Where a column's side keeps what it last fell. */
  const keyOf = (column: d.v2i, side: number) => {
    'use gpu';
    const wrapped = ((column % KEEPS) + KEEPS) % KEEPS;
    return d.u32((wrapped.y * KEEPS + wrapped.x) * 4) + d.u32(side);
  };
  const fallFrom = (place: d.v4i, side: number, floor: number) => {
    'use gpu';
    let fall = fallOut(place, side, floor);
    // A column past the window whose tile has yet to wake drains what it held as it left
    if (floor < 0 && place.z === -2) {
      const was = Kept(keeping.$[keyOf(place.xy, side)]);
      if (std.all(std.eq(was.column, place.xy))) fall = d.vec4f(was.fall);
    }
    return std.select(d.vec4f(), d.vec4f(fall.xyz, d.f32(side)), fall.z > 0);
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
    const straight = fallFrom(past, out, floor);
    if (straight.z > 0) return straight;
    const round = fallFrom(place, toward, floor);
    if (round.z > 0) return std.select(round, d.vec4f(), fallFrom(fluid.placeBeside(place, out), toward, floor).z > 0);
    const facing = fluid.placeBeside(past, out);
    if (fallFrom(past, toward ^ 1, floor).z > 0 || fallFrom(facing, out ^ 1, floor).z > 0) return d.vec4f();
    return fallFrom(facing, toward ^ 1, floor);
  };

  /**
   * Lists the fall out of a place's space on `floor` across side `side`, with the falls it joins at
   * its ends, and whether it is a cascade's step: a fall from the ground's space whose foot falls on.
   */
  const listFall = (place: d.v4i, side: number, floor: number, fall: d.v4f, span: d.v2f) => {
    'use gpu';
    const onX = side < 2;
    const step = std.select(d.vec2i(0, 1), d.vec2i(1, 0), onX);
    // The side to its right, looking the way it falls
    const right = std.select(3 - side, side + 2, onX);
    const sides = sidesOf(onX, fall, besideOf(place, side, right ^ 1, floor), besideOf(place, side, right, floor));
    let cascade = d.u32(0);
    if (floor < 0) {
      const foot = fluid.placeBeside(place, side);
      if (groundFall(foot, side).z > 0) cascade = CASCADE;
    }
    std.atomicAdd(counts.$.open, 1);
    const slot = std.atomicAdd(counts.$.instanceCount, 1);
    if (slot >= FACES) {
      std.atomicSub(counts.$.instanceCount, 1);
      std.atomicAdd(counts.$.lost, 1);
      return;
    }
    const column = std.select(place.xy - step, place.xy, fall.w > 0);
    listing.$[slot] = Face({ column, bits: sides.bits | cascade, lip: fall.x, foot: fall.y, flux: fall.z, left: sides.left, right: sides.right, span });
  };

  /**
   * Lists the fall out of a window column's ground space across `side`, as far as its front has
   * fallen since it began, and a stopped one until its tail lands, keeping what fell there. Only a
   * fall whose water has just reached its dry lip starts its front there; one over a lip that was
   * already wet, as when its column comes into the window or its flow comes back, is whole at once.
   */
  /**
   * Lists a fall `was` kept whose water no longer crosses: whole for `GROWS.grace` after it stopped,
   * then its tail runs down from the lip; and gives what to keep of it.
   */
  const drained = (place: d.v4i, side: number, was: d.Infer<typeof Kept>) => {
    'use gpu';
    const at = time.$;
    let held = Kept(was);
    if (was.ended < was.began) held.ended = at;
    const tail = droppedIn(at - held.ended - GROWS.grace);
    if (tail < was.fall.x - was.fall.y + GROWS.soft + GROWS.ragged) listFall(place, side, GROUND.$, was.fall, d.vec2f(std.select(-WHOLE, tail, at - held.ended > GROWS.grace), droppedIn(at - held.began)));
    else held.fall = d.vec4f();
    return held;
  };
  /**
   * A column of the ring past the window's edges: the fall it held as it left drains as a stopped
   * one does, unless its awake tile already lists it.
   */
  const leftFalls = (place: d.v4i, side: number) => {
    'use gpu';
    const key = keyOf(place.xy, side);
    const was = Kept(keeping.$[key]);
    if (std.any(std.ne(was.column, place.xy)) || was.fall.z <= 0) return;
    if (fallOut(place, side, GROUND.$).z > 0) return;
    const held = drained(place, side, was);
    if (held.ended !== was.ended || std.any(std.ne(held.fall, was.fall))) keeping.$[key] = Kept(held);
  };
  const groundFalls = (place: d.v4i, side: number) => {
    'use gpu';
    const key = keyOf(place.xy, side);
    const fall = fallOut(place, side, GROUND.$);
    const ground = fluid.groundOf(place);
    const wet = ground.y - ground.x > WET;
    const at = time.$;
    let was = Kept(keeping.$[key]);
    const fresh = std.any(std.ne(was.column, place.xy));
    // A column new to the window counts its lip as long wet or long dry, as it stands
    if (fresh) was = Kept({ column: place.xy, began: -1e9, ended: -2e9, fall: d.vec4f(), wetted: std.select(d.f32(1e9), d.f32(-1e9), wet), dried: std.select(d.f32(-1e9), d.f32(1e9), wet) });
    let held = Kept(was);
    // A lip dry for less than `GROWS.dry` stayed wet
    if (wet && was.dried <= at) {
      if (at - was.dried >= GROWS.dry) held.wetted = at;
      held.dried = 1e9;
    }
    if (!wet && was.dried > at) held.dried = at;
    const fromDry = at - held.wetted < GROWS.dry;
    if (fall.z > 0) {
      // A fall starts its front at the lip as it begins or after a pause, if its water came to a dry lip
      if (was.fall.z <= 0 || (was.ended >= was.began && at - was.ended >= GROWS.grace)) held.began = std.select(d.f32(-1e9), at, fromDry);
      // Below any time it began, even the long past of a fall that came whole, which f32 cannot step
      held.ended = -2e9;
      held.fall = d.vec4f(fall);
      listFall(place, side, GROUND.$, fall, d.vec2f(-WHOLE, droppedIn(at - held.began)));
    } else if (was.fall.z > 0) {
      const left = drained(place, side, was);
      held.ended = left.ended;
      held.fall = d.vec4f(left.fall);
    }
    if (fresh || held.began !== was.began || held.ended !== was.ended || held.wetted !== was.wetted || held.dried !== was.dried || std.any(std.ne(held.fall, was.fall))) keeping.$[key] = Kept(held);
  };

  /**
   * Lists the falls out of the window's columns, from the ground's space, 0, and the others, a
   * thread to a column's side, and drains those the ring past its edges held as they left it.
   */
  const list = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8, 1], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      const side = id.z;
      const column = d.vec2i(id.xy) + fluid.cornerOf() - SIDE;
      const local = column - fluid.cornerOf();
      if (std.any(std.lt(local, d.vec2i())) || std.any(std.ge(local, d.vec2i(VOLUME)))) {
        leftFalls(fluid.placeAt(column), side);
        return;
      }
      const place = d.vec4i(column, -1, 0);
      const shelves = fluid.shelvesOf(column);
      groundFalls(place, side);
      for (let k = d.u32(1); k <= shelves.y; k++) {
        const floor = fluid.shelfAt(shelves.x + k - 1).floor;
        const fall = fallOut(place, side, floor);
        if (fall.z > 0) listFall(place, side, floor, fall, SPANNED);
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
          if (fall.z > 0) listFall(place, side, floor, fall, SPANNED);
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
    const nothing = Sheeted({ position: NOWHERE, near: d.vec3f(), normal: d.vec3f(0, 1, 0), deep: 0, drift: d.vec2f(), tag: 0, across: 0, turn: d.vec2f(), clip: d.vec2f(), span: d.vec2f(), end: 1 });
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
    // Falls round an inner corner run into each other: each shows only on its side of the corner's diagonal
    const leftTurned = outOf(d.u32(face.left.w));
    const rightTurned = outOf(d.u32(face.right.w));
    if (part === 2) {
      // The foam where it lands: a ridge along the foot, six steps around and six across, that
      // runs on into the foam of a fall beside it the same way and ends only where none stands
      // It churns once the fall's front lands
      if (cascade || strengthOf(forceOf(face.flux, face.lip - face.foot)) === 0 || face.span.y < face.lip - face.foot) return nothing;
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
      const force = forceOf(there.z, there.x - there.y);
      const drops = std.max(there.x - THICKNESS[1] * 0.5 - there.y, 0.01);
      const lands = std.sqrt((2 * drops) / PULL);
      // and turns as its sheet does towards the way a fall round a corner runs out
      const outward = std.normalize(std.mix(out, std.select(leftTurned, rightTurned, rightward), std.min(std.abs(lateral), 0.5)));
      const landed = edge + outward * (leavingOf(there.z, drops) * lands) + along * lateral + d.vec3f(0, there.y, 0);
      // It boils: its height wavers along it and in time, and it ends where no fall stands beside
      const tapers = std.smoothstep(0, ends + 0.3, std.min(std.select(lateral - from, d.f32(9), leftJoins), std.select(to - lateral, d.f32(9), rightJoins)));
      const lump = perlin3d.sample(d.vec3f(landed.x * 1.4, time.$ * 0.5, landed.z * 1.4));
      const tall = FOAM.tall * strengthOf(force) * tapers * (0.75 + 0.5 * lump);
      const angle = ((d.f32(quad % 6) + corner.y) / 6) * 3.14159265;
      const round = d.vec2f(-std.cos(angle), std.sin(angle));
      const reach = tall * FOAM.out;
      const world = landed + outward * (round.x * reach + reach * 0.25) + d.vec3f(0, round.y * tall - 0.02, 0);
      return Sheeted({
        position: view.viewProjection * d.vec4f(world, 1),
        near: world - view.position,
        normal: std.normalize(outward * (round.x / std.max(reach, 1e-3)) + d.vec3f(0, round.y / std.max(tall, 1e-3), 0)),
        deep: -force,
        drift: d.vec2f(there.x - world.y, world.y - there.y),
        tag: -5 - d.f32(way),
        across: 0,
        turn: d.vec2f(),
        clip: clipOf(world - edge, out, leftTurned, rightTurned),
        span: SPANNED,
        end: 1,
      });
    }
    const k = (d.f32(quad % SEGMENTS) + corner.y) / SEGMENTS;
    // Front and back, each wound to face out, three quads across: an open side thins to an edge
    const front = part === 0;
    const step = std.intdiv(quad, SEGMENTS) + d.u32(corner.x);
    const at = std.select(3 - step, step, front);
    // A short drop's open side frays over more of its width
    const edging = std.mix(EDGE, SLIPS.fray, shortOf(face.lip - face.foot));
    const spans = d.vec4f(-0.5, std.select(d.f32(-1 / 6), -0.5 + edging, leftOpen), std.select(d.f32(1 / 6), 0.5 - edging, rightOpen), 0.5);
    // Across its width the fall turns into the falls it joins, halfway at each side, so a run of
    // them is one curtain with one arc and one edge
    const lateral = spans[at];
    const beside = std.select(face.left, face.right, lateral > 0);
    let fall = std.mix(d.vec3f(face.lip, face.foot, face.flux), beside.xyz, std.abs(lateral));
    // but its top rises to meet the higher lip at a side, so where the lips step no stone shows over it
    fall.x = std.mix(face.lip, std.max(face.lip, beside.x), 2 * std.abs(lateral));
    // and towards the way the fall it joins runs out, so the two turn a corner of the lip together
    const turned = outOf(d.u32(beside.w));
    const outward = std.normalize(std.mix(out, turned, std.abs(lateral)));
    const thick = thickOf(fall.z);
    const halfway = std.mix(THICKNESS[0], THICKNESS[1], thick) * 0.5 * std.mix(1, 0.7, k);
    const fallen = std.max(fall.x - THICKNESS[1] * 0.5 - fall.y, 0.01);
    const ending = std.sqrt((2 * fallen) / PULL);
    // A cascade's step runs a cell out as it falls, onto the next step's lip, but down a short riser it hugs it
    const leaving = leavingOf(fall.z, fallen);
    const speed = std.select(leaving, std.mix(1 / ending, leaving, shortOf(fall.x - fall.y)), cascade);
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
    // Along the lip as this fall's runs; where it turns a corner into the joined one's, the strands
    // that one lays from the corner on, round it, come in over the outer third, half at the corner
    const lip = edge + along * (lateral + fanned);
    const shared = edge + along * std.sign(lateral) * 0.5;
    const turns = beside.w !== d.f32(way);
    const turn = d.vec2f(std.dot(shared, d.vec3f(-turned.z, 0, turned.x) - along), std.select(d.f32(0), d.f32(0.5), turns && (at === 0 || at === 3)));
    return Sheeted({
      position: view.viewProjection * d.vec4f(world, 1),
      near: world - view.position,
      normal: normal * std.select(d.f32(-1), d.f32(1), front),
      deep: fall.z,
      drift: d.vec2f(fall.x - world.y, world.y - fall.y),
      tag: std.select(d.f32(-1), d.f32(-9), cascade) - d.f32(way),
      across: std.dot(lip, along),
      turn,
      clip: clipOf(world - edge, out, leftTurned, rightTurned),
      span: face.span,
      end: std.select(d.f32(1), d.f32(0), (at === 0 && leftEnds) || (at === 3 && rightEnds)),
    });
  };

  /**
   * How much of a fall shows at a pixel, its flux riding in its depth: a thin fall fades in, so one
   * its water crosses only now and then does not blink. A short one needs no fade: its sheet
   * shortens to nothing as its side hands over to a submerged one.
   */
  const fadedOf = (wave: d.Infer<typeof Sheeted>) => {
    'use gpu';
    return std.select(std.smoothstep(0.05, 0.5, wave.deep), d.f32(1), foamOf(wave.tag));
  };

  /** A pixel of a fall, premultiplied by how much of what lies behind it it covers. */
  const shadedAt = (wave: d.Infer<typeof Sheeted>) => {
    'use gpu';
    const at = wave.near + cameras.current.$.position;
    const lip = at.y + wave.drift.x;
    const foot = at.y - wave.drift.y;
    const sheet = fallAt(at, wave.normal, wave.tag, wave.across, wave.turn, lip, foot, wave.deep, wave.end, time.$);
    const body = std.mix(std.mix(SHALLOW, DEEP, std.saturate(wave.deep / 5)), FROTH, sheet.white);
    const color = shading.shadeClear(materials.glossy(body, sheet.rough), shading.pointAt(at, sheet.normal), sheet.cover);
    return Seen({ color: color * (sheet.shown * fadedOf(wave) * spannedOf(wave)) });
  };

  // The foam where a fall lands shows only where it boils up, and a fall only on its side of an
  // inner corner and where it has faded in, so a fall too faint to see hides none behind it
  const cutout = (wave: d.Infer<typeof Sheeted>) => {
    'use gpu';
    if (std.min(wave.clip.x, wave.clip.y) < 0 || fadedOf(wave) < 0.05 || spannedOf(wave) < 0.05) return true;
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
      draws.write({ vertexCount: PART * 3, instanceCount: 0, firstVertex: 0, firstInstance: 0, lost: 0, open: 0 });
      const pass = frame.encoder.beginComputePass();
      list.with(pass).dispatchWorkgroups(KEEPS / 8, KEEPS / 8, 4);
      if (fluid.awakeCount > 0) listFar.with(pass).dispatchWorkgroups(fluid.awakeCount);
      pass.end();
      counted.capture(frame);
    },
    /**
     * How many faces fell when last read back, how many more were left out, past what the list
     * holds, and how many falls the listing found, each one of those.
     */
    get counts() {
      const words = counted.latest;
      return { listed: words?.[1] ?? 0, lost: words?.[4] ?? 0, open: words?.[5] ?? 0 };
    },
    initAsync: () => Promise.all([list.initAsync(), listFar.initAsync()]).then(() => undefined),
    destroy() {
      for (const made of [faces, draws, kept, counted]) made.destroy();
    },
  };
}
