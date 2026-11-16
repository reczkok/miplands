import { cameras, passes, type Frame } from '@typegpu/kit';
import { perlin2d, perlin3d } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { VOLUME } from './cells.ts';
import { cornerOf } from './faces.ts';
import { beds, lineOf, Wave, waterline, type Fluid } from './fluid.ts';

/** A surface this much over its neighbour's falls to it as an upright sheet; nearer, the two join. */
export const FALL = 0.5;
/** How fast falling water gathers speed, in cells a second each second, and how fast it leaves the lip. */
const PULL = 25;
const LEAVES = 1.2;
/** Streaks this many cells across. */
const STRAND = 0.14;
const NOWHERE = d.vec4f(0, 0, 2, 1);
/**
 * A fall with body leaves its lip this fast, in cells a second, and is this thick, thin water to
 * thick; its sheet starts `LEAD` seconds of flight before the lip and bends down in `SEGMENTS`.
 */
const LAUNCH = [1, 3.2] as const;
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
export const streakAt = (across: number, ran: number, thick: number, time: number) => {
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
export const ranOf = (dropped: number) => {
  'use gpu';
  return (std.sqrt(LEAVES * LEAVES + 2 * PULL * std.max(dropped, 0)) - LEAVES) / PULL;
};

/** How thick water flowing over a face this fast, in cells a second, falls: 0 thin, 1 a closed sheet. */
export const thickOf = (flux: number) => {
  'use gpu';
  return std.smoothstep(0.4, 5, flux);
};

/**
 * A point of a fall's sheet: its normal, how much it covers what lies behind, how white and how
 * rough it is, and how much of it is there at all, reflections included.
 */
export const Sheet = d.struct({ normal: d.vec3f, cover: d.f32, white: d.f32, rough: d.f32, shown: d.f32 });

/**
 * A fall's sheet with body at `world`, where its surface turns `normal` out, falling `out`, from
 * its lip to its foot with `flux` crossing it, in cells a second: strands round in section that
 * catch the light on their own, a core that whitens as it falls and a foot that breaks up.
 */
export const bodyAt = (world: d.v3f, normal: d.v3f, out: d.v3f, lip: number, foot: number, flux: number, time: number) => {
  'use gpu';
  const along = d.vec3f(-out.z, 0, out.x);
  const across = std.dot(world, along);
  const dropped = lip - world.y;
  const ran = ranOf(dropped);
  const thick = thickOf(flux);
  const strand = strandAt(across, ran, time);
  const fine = strandAt(across * 2.3 + 11.3, ran * 1.6, time);
  // Strands are round: their slope across tilts the surface
  const step = STRAND * 0.25;
  const slope = (strandAt(across + step, ran, time) - strand) / step;
  const tilted = std.normalize(normal - along * (slope * STRAND * ROUND));
  const strands = std.max(coverOf(strand, std.mix(0.15, 0.55, thick)), coverOf(fine, 0.1) * 0.85);
  // Thin water is its strands over a wet film; thick water closes, and both break up over the foot
  const whole = 1 - std.smoothstep(0.05, std.mix(0.25, 0.9, thick), dropped);
  const breaking = std.smoothstep(0.15, 0.7, world.y - foot);
  const film = std.mix(0.08, 0.25, thick);
  const sheet = std.max(std.mix(film + strands * (1 - film), 1, thick * breaking), whole * std.mix(0.6, 1, thick));
  // Inside it, seen through the strands along the ray, a slower, wider and duller layer slides
  const ray = std.normalize(world - cameras.current.$.position);
  const inner = world + ray * (std.mix(0.05, 0.25, thick) / std.max(-std.dot(ray, normal), 0.25));
  const core = coverOf(strandAt(std.dot(inner, along) * 0.55 + 23.7, ranOf(lip - inner.y), time * 0.7), std.mix(0.25, 0.75, thick)) * std.mix(0.45, 0.85, thick);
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
export const strengthOf = (force: number) => {
  'use gpu';
  const x = std.saturate((force - FOAM.from) / (FOAM.full - FOAM.from));
  return ((x * x) / (x + 0.1)) * 1.1;
};

/** The boiling foam where a fall `force` strong lands, at `world`: from about -1 to 1, there above 0. */
export const frothAt = (world: d.v3f, force: number, time: number) => {
  'use gpu';
  const boiling = world * 2.6 + d.vec3f(time * 0.15, -time * 0.9, time * 0.2);
  const froth = perlin3d.sample(boiling) + perlin3d.sample(boiling * 2.3 + 7.7) * 0.4;
  return froth + std.mix(-1.5, 0.55, std.smoothstep(0, 0.45, strengthOf(force)));
};

/**
 * The foam where a fall `force` strong lands, at `world`, its surface turned `normal` out: soft,
 * turned by its own lumps, whiter the stronger the fall.
 */
export const moundAt = (world: d.v3f, normal: d.v3f, force: number, time: number) => {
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

/** Whether a pixel of the waterline lies on a fall, from its churn. */
export const isFall = (churn: number) => {
  'use gpu';
  return churn < 0;
};

/**
 * A pixel of a fall, by its churn: a sheet with body, which carries the way it falls in a churn
 * from -1 to -4; or the foam where it lands, from -5 to -8, with its flux times its drop squared
 * below 0 in `flux`.
 */
export const fallAt = (world: d.v3f, normal: d.v3f, churn: number, lip: number, foot: number, flux: number, time: number) => {
  'use gpu';
  if (churn < 0) {
    const code = d.u32(-churn - 0.5);
    if (code >= 4) return moundAt(world, normal, -flux, time);
    const way = code % 4;
    const sign = std.select(d.f32(1), d.f32(-1), (way & 1) === 1);
    const out = std.select(d.vec3f(0, 0, sign), d.vec3f(sign, 0, 0), way < 2);
    return bodyAt(world, normal, out, lip, foot, flux, time);
  }
  return Sheet({ normal, cover: 0, white: 0, rough: 0, shown: 1 });
};

/**
 * Streaks on water running over a slope, `drift` its speed in cells a second, laid along the flow
 * with the falls' strands so the two read as the same water: from 0 to 1.
 */
export const runAt = (xz: d.v2f, drift: d.v2f, deep: number, time: number) => {
  'use gpu';
  const swift = std.max(std.length(drift), 0.3);
  const way = drift / swift;
  return streakAt(std.dot(xz, d.vec2f(-way.y, way.x)), std.dot(xz, way) / swift, std.smoothstep(0.1, 1, deep), time);
};

/** Whether a fall's fragment lies behind the land drawn there, which the water's pass reads. */
const behindLand = (wave: d.Infer<typeof Wave>) => {
  'use gpu';
  return wave.position.z <= std.textureLoad(beds.$.depth, d.vec2i(wave.position.xy), 0);
};

/** A face of the window water falls over: its column, then the face's axis, its way and its open sides as bits. */
const Face = d.struct({ column: d.vec2i, bits: d.u32, lip: d.f32, foot: d.f32, flux: d.f32 });
const Draw = d.struct({ vertexCount: d.u32, instanceCount: d.atomic(d.u32), firstVertex: d.u32, firstInstance: d.u32 });

/**
 * Creates the falls: on each face between two columns of the window where the higher's water
 * stands more than `FALL` over the lower's surface, the lower's surface stands no higher than the
 * higher's ground and the water crosses to it, a sheet from its lip to the
 * lower surface, arcing out with body, and the foam where it lands, into the waterline the sea shades.
 */
export function create(root: TgpuRoot, fluid: Fluid, time: TgpuUniform<d.F32>) {
  const faces = root.createBuffer(d.arrayOf(Face, FACES)).$usage('storage');
  const listed = faces.as('readonly');
  const listing = faces.as('mutable');
  const draws = root.createBuffer(Draw).$usage('storage', 'indirect');
  const counts = draws.as('mutable');

  /**
   * The fall over a column's face towards +x or +z, as its lip, foot, flux and way along the axis
   * (1 towards +, -1 towards -), or none, with flux 0.
   */
  const crossing = (column: d.v2i, onX: boolean) => {
    'use gpu';
    const step = std.select(d.vec2i(0, 1), d.vec2i(1, 0), onX);
    const here = fluid.columnAt(column);
    const there = fluid.columnAt(column + step);
    if (here.x < 0 || there.x < 0) return d.vec4f();
    const tops = d.vec2f(here.x + here.y + here.z, there.x + there.y + there.z);
    const falling = tops.x > tops.y;
    const lip = std.max(tops.x, tops.y);
    const foot = std.min(tops.x, tops.y);
    // A thin fall drains its lip to a film, so what crosses tells a fall rather than what stands there;
    // where the lower water stands over the higher's ground the two are one body, sloping, not falling
    if (lip - foot <= FALL || foot > std.select(there.x, here.x, falling)) return d.vec4f();
    const outs = fluid.outAt(std.select(column + step, column, falling));
    // The water the higher sends across: towards + from this column, towards - from that one
    const flux = std.select(std.select(outs.w, outs.z, falling), std.select(outs.y, outs.x, falling), onX);
    if (flux <= 0.05) return d.vec4f();
    return d.vec4f(lip, foot, flux, std.select(d.f32(-1), d.f32(1), falling));
  };

  /** Lists the faces of the window water falls over, with which of their sides stand open. */
  const list = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8, 1], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= VOLUME || id.y >= VOLUME) return;
      const onX = id.z === 0;
      const column = d.vec2i(id.xy) + fluid.cornerOf();
      const fall = crossing(column, onX);
      if (fall.z === 0) return;
      const step = std.select(d.vec2i(0, 1), d.vec2i(1, 0), onX);
      const along = d.vec2i(-step.y, step.x) * d.i32(fall.w);
      // A side stands open where the face beside does not fall the same way from about as high to about as low
      const left = crossing(column - along, onX);
      const right = crossing(column + along, onX);
      const leftOff = std.abs(left.xy - fall.xy);
      const rightOff = std.abs(right.xy - fall.xy);
      const leftOpen = left.z === 0 || left.w !== fall.w || std.max(leftOff.x, leftOff.y) > 0.25;
      const rightOpen = right.z === 0 || right.w !== fall.w || std.max(rightOff.x, rightOff.y) > 0.25;
      const slot = std.atomicAdd(counts.$.instanceCount, 1);
      if (slot >= FACES) {
        std.atomicSub(counts.$.instanceCount, 1);
        return;
      }
      const bits = d.u32(std.select(2, 0, onX)) + d.u32(std.select(1, 0, fall.w > 0)) + std.select(d.u32(0), d.u32(4), leftOpen) + std.select(d.u32(0), d.u32(8), rightOpen);
      listing.$[slot] = Face({ column, bits, lip: fall.x, foot: fall.y, flux: fall.z });
    }),
  });

  /**
   * A corner of a fall's sheet with body, its front, back, then the foam where it lands: water
   * leaves the lip at a speed its flux sets and falls in an arc, a slab its flux thick, the sides
   * fanning out where no fall stands beside.
   */
  const bodyCorner = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    const nothing = Wave({ position: NOWHERE, near: d.vec3f(), normal: d.vec3f(0, 1, 0), deep: 0, drift: d.vec2f(), churn: 0 });
    const face = listed.$[instanceIndex];
    const part = std.intdiv(vertexIndex, PART);
    const local = vertexIndex % PART;
    const quad = std.intdiv(local, 6);
    const leftOpen = (face.bits & 4) !== 0;
    const rightOpen = (face.bits & 8) !== 0;
    const onX = (face.bits & 2) === 0;
    const sign = std.select(d.f32(1), d.f32(-1), (face.bits & 1) === 1);
    const out = std.select(d.vec3f(0, 0, sign), d.vec3f(sign, 0, 0), onX);
    const along = d.vec3f(-out.z, 0, out.x);
    const cell = d.vec2f(face.column);
    const edge = std.select(d.vec3f(cell.x + 0.5, 0, cell.y + 1), d.vec3f(cell.x + 1, 0, cell.y + 0.5), onX);
    const corner = cornerOf(local);
    // Below 0, the way it falls: from -1 on its sheets, from -5 on the foam where it lands
    const way = std.select(d.f32(2), d.f32(0), onX) + std.select(d.f32(0), d.f32(1), sign < 0);
    const view = cameras.current.$;
    if (part === 2) {
      // The foam where it lands: a ridge along the foot, six steps around and six across, that
      // runs on into the foam of a fall beside it the same way and ends only where none stands
      if (strengthOf(face.flux * (face.lip - face.foot) * (face.lip - face.foot)) === 0) return nothing;
      const across = std.intdiv(quad, 6) + d.u32(corner.x);
      const sideways = d.vec2i(d.i32(along.x), d.i32(along.z));
      const left = crossing(face.column - sideways, onX);
      const right = crossing(face.column + sideways, onX);
      const leftJoins = left.z > 0 && left.w === sign;
      const rightJoins = right.z > 0 && right.w === sign;
      const ends = (face.lip - face.foot) * FAN + 0.2;
      const from = -0.5 - std.select(ends, d.f32(0), leftJoins);
      const to = 0.5 + std.select(ends, d.f32(0), rightJoins);
      const lateral = std.mix(from, to, d.f32(across) / 6);
      // Towards a joined side it takes on half that fall's, so the two meet
      const rightward = lateral > 0;
      const meets = std.select(d.f32(0), 0.5 * std.smoothstep(0, 0.5, std.min(std.abs(lateral), 0.5)), std.select(leftJoins, rightJoins, rightward));
      const there = std.mix(d.vec3f(face.lip, face.foot, face.flux), std.select(left.xyz, right.xyz, rightward), meets);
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
      return Wave({
        position: view.viewProjection * d.vec4f(world, 1),
        near: world - view.position,
        normal: std.normalize(out * (round.x / std.max(reach, 1e-3)) + d.vec3f(0, round.y / std.max(tall, 1e-3), 0)),
        deep: -force,
        drift: d.vec2f(there.x - world.y, world.y - there.y),
        churn: -5 - way,
      });
    }
    const k = (d.f32(quad % SEGMENTS) + corner.y) / SEGMENTS;
    const thick = thickOf(face.flux);
    const speed = std.mix(LAUNCH[0], LAUNCH[1], thick);
    const halfway = std.mix(THICKNESS[0], THICKNESS[1], thick) * 0.5 * std.mix(1, 0.7, k);
    const fallen = std.max(face.lip - THICKNESS[1] * 0.5 - face.foot, 0.01);
    const ending = std.sqrt((2 * fallen) / PULL);
    const flight = k * (ending + LEAD);
    const t = flight - LEAD;
    const middle = out * (speed * t) + d.vec3f(0, face.lip - halfway - 0.5 * PULL * std.max(t, 0) * t, 0);
    const bend = std.normalize(d.vec2f(PULL * t, speed));
    const normal = out * bend.x + d.vec3f(0, bend.y, 0);
    // Where no fall stands beside, the side fans out and wavers
    const fan = (face.lip - middle.y) * FAN * (0.6 + 0.8 * perlin2d.sample(d.vec2f(k * 3 + cell.x * 0.37, cell.y * 0.41)));
    const lefts = -0.5 - std.select(d.f32(0), fan, leftOpen);
    const rights = 0.5 + std.select(d.f32(0), fan, rightOpen);
    // Front and back, each wound to face out, three quads across: an open side thins to an edge
    const front = part === 0;
    const step = std.intdiv(quad, SEGMENTS) + d.u32(corner.x);
    const at = std.select(3 - step, step, front);
    const spans = d.vec4f(lefts, -0.5 + std.select(d.f32(0), EDGE, leftOpen), 0.5 - std.select(d.f32(0), EDGE, rightOpen), rights);
    const thinned = (at === 0 && leftOpen) || (at === 3 && rightOpen);
    const half = std.select(halfway, d.f32(0), thinned);
    const world = edge + middle + along * spans[at] + normal * std.select(-half, half, front);
    return Wave({
      position: view.viewProjection * d.vec4f(world, 1),
      near: world - view.position,
      normal: normal * std.select(d.f32(-1), d.f32(1), front),
      deep: face.flux,
      drift: d.vec2f(face.lip - world.y, world.y - face.foot),
      churn: -1 - way,
    });
  };

  return {
    /** The falls, as `record` last listed them, into the waterline the sea reads. */
    bodies: passes.drawing({
      label: 'fall bodies',
      Vertex: Wave,
      at: bodyCorner,
      // The foam where a fall lands shows only where it boils up
      cutout: (wave: d.Infer<typeof Wave>) => {
        'use gpu';
        if (behindLand(wave)) return true;
        if (wave.churn > -4.5) return false;
        return frothAt(wave.near + cameras.current.$.position, -wave.deep, time.$) < 0;
      },
      pixelOf: lineOf,
      color: waterline,
      primitive: { cullMode: 'back' },
      draw: (pass) => pass.drawIndirect(draws),
    }),
    /** Lists the faces water falls over for `bodies`. */
    record(frame: Frame) {
      draws.write({ vertexCount: PART * 3, instanceCount: 0, firstVertex: 0, firstInstance: 0 });
      const pass = frame.encoder.beginComputePass();
      list.with(pass).dispatchWorkgroups(VOLUME / 8, VOLUME / 8, 2);
      pass.end();
    },
    initAsync: () => list.initAsync(),
    destroy() {
      for (const made of [faces, draws]) made.destroy();
    },
  };
}
