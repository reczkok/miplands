import { bindings, cameras, clock, materials, passes, readback, shading, type Frame } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { sequence } from './blasts.ts';
import { FALL } from './falls.ts';
import { placeOf, SIDE, tileKey } from './bricks.ts';
import { SEA, VOLUME } from './cells.ts';
import { heightOf, LEVEL, stillOf, surfaceOf, volcanoNear, wetOf } from './land.ts';
import { AWAKE, MARGIN, RESTS, SPAN, WATERS, type Terrain } from './terrain.ts';
/** The sim's step, how hard a difference of surfaces drives a flow, and how much of a flow lasts a step. */
export const STEP = 1 / 60;
const PULL = 30;
const KEEPS = 0.985;
/**
 * Lava keeps less of its flow than water. Its heat runs from 1 as it wells to `SOLID`, where it
 * sets to rock, and it stiffens as it cools: runny, it flows at a share of water's pull, holds
 * only a gentle slope at rest and leaves a thin film where it ran; nearly set, it barely moves,
 * holds a steep slope and a thick film.
 */
const LAVA_KEEPS = 0.92;
const SOLID = 0.1;
const RUNNY = { pull: 0.3, holds: 0.03, film: 0.06 };
const STIFF = { pull: 0.02, holds: 0.5, film: 0.4 };
/** The heat lava loses a second, and more over its depth as it thins, so its edges set first. */
const COOLS = { base: 0.006, thin: 0.004 };
/** Rock lava just set into keeps glowing on what stands by it at this share of molten lava's, fading over this many seconds. */
const EMBERS = { glow: 0.35, seconds: 40 };
/** Depths under this hold no water or lava to draw, meet or burn; water this thin dries away this fast. */
export const WET = 0.02;
const DRIES = 0.05;
/**
 * A crater's floor, this near its volcano's centre in its radii, holds a lake of lava this deep
 * that stays molten, refilling this fast in cells a second.
 */
const LAKE = { reach: 0.085, depth: 1.2, rate: 2 };
/** The share of a volcano's radius from its centre that is hot rock, where a blast lets lava out. */
const HOT = 0.6;
/** Lava set to rock where it meets water, in cells a second, and water boiled off for each cell of it. */
const QUENCH = 1.5;
const BOILS = 0.6;
/**
 * Water falling into a column from a surface this much higher churns it, by the flow times the
 * drop past this, the churn following it at this share a step.
 */
const CHURNS = { drop: 1.5, follows: 0.04 };
/** Water churned this hard throws up spray, from this many columns at most. */
const SPRAYS = 0.5;
const SPRAYING = 48;
/** The share of lava's glow that spreads to each column further from it. */
const SPREADS = 0.82;
/** Lava this deep and this hot burns what grows where it lies. */
const BURNS = { deep: 0.1, hot: 0.3 };

/**
 * What the GPU tells the CPU of: a cell of glass set where lava met water, a column lava burned,
 * and a cell of rock lava cooled into, a new cell over the ground or the ground's top turned.
 */
export const Event = { glass: 0, burn: 1, cool: 2 } as const;
const RING = 4096;
/** The side of the tiles lava's pools are counted in, in columns. */
const TILE = 16;
/** The side of the square of columns about the player read back every frame, in columns. */
const PROBED = 8;
/** Seconds of steps a pour waits for a tile it reaches to be stepped before it is dropped. */
const WAITS = 30;
/** Pours running at once. */
const POURS = 16;

const LAKED = 1;
const HEATED = 2;
const BURNT = 4;
/** A slot that holds a column, not the empty one it starts with. */
const OWNED = 8;
/**
 * The side of the square of world columns whose lava is kept when they leave the window and given
 * back when they return, a column's place being its world column wrapped to it. Water goes back to
 * the tiles.
 */
const KEPT = 512;
/** A column's lava as it left the window. */
const Kept = d.struct({ owner: d.vec2i, lava: d.f32, melt: d.f32, kept: d.u32 });
/** The window's tiles a side, and a tile's columns. */
const TILES = VOLUME / SIDE;
const COLUMNS = SIDE * SIDE;
/** A tile that holds no water of its own. */
const SHUT = 0xffffffff;
/**
 * The tiles of the window as it stood when it last took its columns, and as it stands now, by
 * their least tile: the slot of each one's water in the pools, the old window's first, or `SHUT`.
 */
const Tiles = d.struct({
  before: d.vec2i,
  after: d.vec2i,
  slots: d.arrayOf(d.vec4u, (2 * TILES * TILES) / 4),
  /** The awake index each tile of this window had as it came in, or `SHUT`. */
  awake: d.arrayOf(d.vec4u, (TILES * TILES) / 4),
  /** The awake index each tile of the old window that left it woke to, for its columns' flows, or `SHUT`. */
  leaving: d.arrayOf(d.vec4u, (TILES * TILES) / 4),
});
/** Tiles of the window whose water moved or that took a slot, to write into their slots: each one's least column over 16 and its slot. */
const Stored = d.struct({ count: d.u32, tiles: d.arrayOf(d.vec4i, TILES * TILES) });
/**
 * What lies past an awake tile's side, or past the window's edge, besides another awake tile by
 * its index: the window, a tile no one touched, which holds the generator's water and gives the
 * sea's, or a touched tile asleep, a wall. A tile woken and waiting for its bed holds the flows
 * across its faces as they stand, and no water crosses them until it steps.
 */
const WAITING = 0xfffffffc;
const WINDOW = 0xfffffffd;
const UNTOUCHED = 0xfffffffe;
const ASLEEP = SHUT;
/**
 * An awake tile: where it is, its water's slot in the pools, or `SHUT` where the index is free,
 * whether it just woke, `FRESH` with no flows yet or `HANDED` the flows of the window's columns
 * it took, what lies past its sides, +x, -x, +z and -z, and the slot of the water past each side
 * that is not awake, or `SHUT` where that water is the generator's.
 */
const Awake = d.struct({ tile: d.vec2i, slot: d.u32, fresh: d.u32, sides: d.vec4u, slots: d.vec4u, edited: d.u32 });
/** Of `Awake.edited`: a bit for each side whose tile's land was edited, then one for the tile's own. */
const EDITED = 16;
const FRESH = 1;
const HANDED = 2;
const Far = d.struct({ tiles: d.arrayOf(Awake, AWAKE) });
/** The window's tiles with one more each way, by their place from its least tile less one. */
const AROUND = TILES + 2;
/** What lies past each tile about the window, as `Awake.sides` gives it, and its water's slot where it has one. */
const Ring = d.struct({
  codes: d.arrayOf(d.vec4u, AROUND * AROUND),
  /** A bit for each tile of the window whose land was edited. */
  edited: d.vec2u,
});
/** Words of the window's ring of activity bits, a bit a tile about it. */
const RINGED = Math.ceil((AROUND * AROUND) / 32);
/**
 * Words of activity, kept by the steps until a packet copies them out: two for each awake tile,
 * the depth its columns moved, summed step by step in millionths of a cell, and its marks, then
 * the window's ring.
 */
const ACTIVITY = AWAKE * 2 + RINGED + 4;
/** Where the window's tiles' bits begin in the activity: those whose water is not at rest, then those that hold water. */
const WINDOWED = AWAKE * 2 + RINGED;
const MILLIONTHS = 1e6;
/** Marks: a bit for each side whose closed face has a head past it, then that water crosses a face fast. */
const FLOWING = 16;
/** A mark of a tile whose water is not at rest, as the generator left it. */
const DIFFERS = 32;
/**
 * A wet side standing this much over the other side's surface, or its bed, across a closed face
 * asks for the tile past it.
 */
const WAKE_HEAD = 0.05;
/** A face whose flux passes this, in cells a second, keeps its tile awake. */
const FLUX = 0.05;
/** An awake tile's words are laid again once its depths moved this much since they last were; one that moved less keeps quiet. */
const LAYS_AT = 0.02;
/** Quiet packets in a row that put an awake tile to sleep, and the seconds between packets. */
const SLEEPS = 10;
const PACKET = 0.1;

/** A column of the window: whose it is, the fluids it holds and their flows to its four sides. */
const Cell = d.struct({
  owner: d.vec2i,
  water: d.f32,
  lava: d.f32,
  /** Flows out towards +x, -x, +z and -z, in cells a second. */
  waterOut: d.vec4f,
  lavaOut: d.vec4f,
  /** Lava set to rock short of a whole cell, and the cells of rock told of but not yet in the ground. */
  rock: d.f32,
  built: d.f32,
  /** The ground the column stood on at the last step. */
  seen: d.f32,
  flags: d.u32,
  /** The glow of lava around the column, and how fast its water moves, in cells a second along x and z. */
  heat: d.f32,
  drift: d.vec2f,
  /**
   * The top of the column's fluids as the last flows were set, for its neighbours to know how far
   * their water falls from it, and how hard water falling into the column churns it.
   */
  top: d.f32,
  churn: d.f32,
  /** The glow the column takes on at the next step, spread from its neighbours'. */
  glow: d.f32,
  /** The lava's heat, from 1 as it wells to `SOLID`, and the same as the last flows were set, for the neighbours its lava runs to. */
  melt: d.f32,
  melted: d.f32,
  /** What is left of the heat of rock the lava set into here, from 1 as it sets. */
  embers: d.f32,
});
const Events = d.struct({ written: d.atomic(d.u32), items: d.arrayOf(d.vec4i, RING) });
/** Water or lava poured on the columns within `reach` of a column, in cells a second each; lava only on hot rock when `hot`. */
const Pour = d.struct({ at: d.vec2i, reach: d.f32, water: d.f32, lava: d.f32, hot: d.u32 });
const Pours = d.struct({ count: d.u32, items: d.arrayOf(Pour, POURS) });

/** The columns at the window's edge over which its water's drift fades to the far water's none. */
const EDGE_RUNS = 8;
const SIDES = tgpu.const(d.arrayOf(d.vec2i, 4), [d.vec2i(1, 0), d.vec2i(-1, 0), d.vec2i(0, 1), d.vec2i(0, -1)]);

/** The flow along a side of `flows`, by the side's index in `SIDES`. */
const along = (flows: d.v4f, side: number) => {
  'use gpu';
  return std.select(std.select(flows.w, flows.z, side === 2), std.select(flows.y, flows.x, side === 0), side < 2);
};

/** A quad's corners as two triangles, as offsets from its column. */
const QUAD = tgpu.const(d.arrayOf(d.vec2i, 6), [d.vec2i(0, 0), d.vec2i(0, 1), d.vec2i(1, 0), d.vec2i(1, 0), d.vec2i(0, 1), d.vec2i(1, 1)]);
const NOWHERE = d.vec4f(0, 0, 2, 1);

/** A corner of the water's surface, from the eye, with its normal and what the water does there. */
/**
 * The land's depth, which the water drawn into the waterline stands in front of in a pass whose
 * depth is the water's own, so the nearest water holds each pixel; the land's colour, whose alpha
 * says what level it was drawn from; and the nearest depth its fades laid, which says it with the
 * depth where no level's land drew the pixel.
 */
export const beds = bindings.layout({ depth: { texture: d.textureDepth2d() }, land: { texture: d.texture2d(d.f32) }, nearest: { texture: d.textureDepth2d() } });
export const Wave = d.struct({
  position: d.vec4f,
  near: d.vec3f,
  normal: d.vec3f,
  /** How deep the water is, and how it runs and churns. */
  deep: d.f32,
  drift: d.vec2f,
  churn: d.f32,
});
/** A corner of the lava's surface, from the eye, and the lava's heat there. */
const Flow = d.struct({ position: d.vec4f, world: d.vec3f, near: d.vec3f, melt: d.f32 });
const Seen = d.struct({ color: d.vec4f });
/** No water: the distance a pixel of the waterline holds where none was drawn, as bits. */
const DRY = 0x7f7fffff;
/**
 * The water's surface over the window as the sea reads it, a pixel at a time: its distance from
 * the eye along the pixel's ray, its normal's x and z, its depth and churn, and its drift, packed
 * into bits.
 */
export const waterline = passes.output(d.vec4u, {
  clear: d.vec4u(DRY, 0, 0, 0),
  write: (line: d.Infer<typeof Line>) => {
    'use gpu';
    return d.vec4u(line.bits);
  },
});
const Line = d.struct({ bits: d.vec4u });
/** A pixel of the water's surface as the waterline holds it. */
export const lineOf = (wave: d.Infer<typeof Wave>) => {
  'use gpu';
  const normal = std.normalize(wave.normal);
  return Line({
    bits: d.vec4u(
      std.bitcastF32toU32(std.length(wave.near)),
      std.pack2x16float(normal.xz),
      std.pack2x16float(d.vec2f(wave.deep, wave.churn)),
      std.pack2x16float(wave.drift),
    ),
  });
};
const Around = d.struct({ top: d.f32, deep: d.f32, churn: d.f32, drift: d.vec2f, melt: d.f32, wet: d.f32 });
const Unpacked = d.struct({ distance: d.f32, normal: d.vec3f, deep: d.f32, drift: d.vec2f, churn: d.f32 });
/** Unpacks a pixel of the waterline: its distance, normal, depth, drift and churn. */
export const waveOf = (bits: d.v4u) => {
  'use gpu';
  const xz = std.unpack2x16float(bits.y);
  const held = std.unpack2x16float(bits.z);
  return Unpacked({
    distance: std.bitcastU32toF32(bits.x),
    normal: d.vec3f(xz.x, std.sqrt(std.max(1 - std.dot(xz, xz), 0)), xz.y),
    deep: held.x,
    drift: std.unpack2x16float(bits.w),
    churn: held.y,
  });
};
/**
 * Lava's crust, hot and nearly set, its glow where the crust breaks, deep red at a crack's edge
 * and orange in a hot one's middle, and how fast the crust drifts.
 */
const CRUST = d.vec3f(0.008, 0.0065, 0.006);
const COLD = d.vec3f(0.035, 0.033, 0.032);
const GLOW = d.vec3f(1.1, 0.1, 0.008);
const BLAZE = d.vec3f(3, 1.05, 0.12);
const DRIFT = 0.07;
/** The side of the square of plates whose middles lava's crust draws, repeating past it. */
const PLATES = 128;
/** The light lava casts on what stands by it, at full glow. */
const WARMTH = d.vec3f(2.2, 0.75, 0.15);

/** A pour the CPU keeps running for a while. */
interface Running {
  at: [number, number];
  reach: number;
  water: number;
  lava: number;
  hot: boolean;
  left: number;
  /** Seconds of steps it has been held back for, since it last ran. */
  held: number;
  dropped?: () => unknown;
}

/**
 * Creates the water and lava over the volume's columns: each column holds a depth of each,
 * flowing to its four neighbours as their surfaces differ, the water freely and the lava thickly,
 * at a fixed step on the GPU. A column coming into the window takes the water its tile holds, or
 * the generator's still water over the land as it was, and gives it back to its tile as it leaves,
 * if its tile holds its own; a tile gets its own water once water near it moved. Past the window's
 * edge the sea stands at its level and anything else holds still. Volcano craters well with lava;
 * lava that meets water sets to rock, and lava burns what grows where it runs. A column keeps its
 * slot as the window moves, a slot being its world column wrapped to the window's size.
 */
export function create(root: TgpuRoot, terrain: Terrain, time: TgpuUniform<d.F32>) {
  const sim = clock.fixedStep({ step: STEP, maxSteps: 3 });
  const cells = root.createBuffer(d.arrayOf(Cell, VOLUME * VOLUME)).$usage('storage');
  const events = root.createBuffer(Events).$usage('storage');
  const pours = root.createBuffer(Pours).$usage('storage');
  /**
   * Each column's water, lava, the lava's heat and its churn by its slot, for the CPU to know
   * where the player swims and lava glows and where water moved, then the window's corner they
   * belong to.
   */
  const depths = root.createBuffer(d.arrayOf(d.vec4f, VOLUME * VOLUME + 1)).$usage('storage');
  const keeps = root.createBuffer(d.arrayOf(Kept, KEPT * KEPT)).$usage('storage');
  const keep = keeps.as('mutable');
  const cell = cells.as('mutable');
  const held = cells.as('readonly');
  const told = events.as('mutable');
  const poured = pours.as('readonly');
  const depth = depths.as('mutable');
  /**
   * The columns about a column, its corner first, read back every frame, so the CPU knows where
   * the player swims without waiting for the window's: the corner, then each column's water, lava,
   * heat and the ground its water lies on.
   */
  const probeAt = root.createUniform(d.vec2i);
  const probes = root.createBuffer(d.arrayOf(d.vec4f, PROBED * PROBED + 1)).$usage('storage');
  const probed = probes.as('mutable');
  const grounds = terrain.grounds.as('readonly');
  const map = terrain.maps.as('readonly');
  const stills = terrain.stills.as('readonly');
  const pool = terrain.pools.as('mutable');
  const tiled = root.createUniform(Tiles);
  const storing = root.createUniform(Stored);
  /** Each awake tile's flows, as the window's columns keep theirs, 16 × 16 a tile by its index. */
  const farFlows = root.createBuffer(d.arrayOf(d.vec4f, AWAKE * COLUMNS)).$usage('storage');
  const flowed = farFlows.as('mutable');
  /**
   * What the steps of a frame did, for the CPU to keep the awake tiles: each awake tile's largest
   * change of a depth in a step, as bits, and which of its sides water came moving up to; then a
   * bit for each tile about the window water came moving up to; then the window's tiles' bits.
   */
  const activities = root.createBuffer(d.arrayOf(d.atomic(d.u32), ACTIVITY)).$usage('storage');
  const activity = activities.as('mutable');
  /** The activity as a packet copied it out, for the CPU to read back. */
  const packets = root.createBuffer(d.arrayOf(d.u32, ACTIVITY));
  const far = root.createUniform(Far);
  const ringed = root.createUniform(Ring);
  /** Whether each tile about the window is wholly the generator's sea, by its place in the ring. */
  const ringSeas = root.createBuffer(d.arrayOf(d.u32, AROUND * AROUND)).$usage('storage');
  const ringSea = ringSeas.as('mutable');
  const bed = terrain.beds.as('readonly');
  const rim = terrain.rims.as('readonly');
  const seaSides = terrain.seas.as('readonly');
  /** Of a tile's columns in a step: the most a depth moved, as bits, and the marks they set. */
  const stirring = tgpu.workgroupVar(d.atomic(d.u32));
  const marking = tgpu.workgroupVar(d.atomic(d.u32));
  const { where } = terrain;
  /**
   * Each slot's glow and the height of its lava's top, texel for slot, for what lava lights to
   * read without binding the sim's buffers: wrapping, a texel's neighbours are its column's.
   */
  const warmth = root.createTexture({ size: [VOLUME, VOLUME], format: 'rgba16float' }).$usage('storage', 'sampled');
  const warming = warmth.createView(d.textureStorage2d('rgba16float', 'write-only'));
  const warmed = warmth.createView(d.texture2d(d.f32));
  const wrapping = root.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat' });
  /** Where in its square each plate of lava's crust has its middle, scattered once. */
  const random = sequence(0x1a7a);
  const middles = root
    .createBuffer(d.arrayOf(d.vec2f, PLATES * PLATES), Array.from({ length: PLATES * PLATES }, () => d.vec2f(random(), random())))
    .$usage('storage');
  const middle = middles.as('readonly');

  /**
   * How far a point of lava's crust lies from the seam between its plate and the next: plates a
   * cell or two across about middles scattered one to a square, and the distance from the nearest
   * middle to the second nearest's.
   */
  const seamAt = (p: d.v2f) => {
    'use gpu';
    const square = d.vec2i(std.floor(p));
    let nearest = d.f32(9);
    let second = d.f32(9);
    for (let n = 0; n < 9; n++) {
      const cell = square + d.vec2i(n % 3 - 1, std.intdiv(n, 3) - 1);
      const wrapped = ((cell % PLATES) + PLATES) % PLATES;
      const away = std.distance(p, d.vec2f(cell) + middle.$[wrapped.y * PLATES + wrapped.x]);
      second = std.min(second, std.max(nearest, away));
      nearest = std.min(nearest, away);
    }
    return second - nearest;
  };

  /** The window's corner: the volume's, in world columns. */
  const cornerOf = () => {
    'use gpu';
    return where.$.levels[0].xy + MARGIN;
  };
  /** The slot that holds a world column. */
  const slotOf = (column: d.v2i) => {
    'use gpu';
    const wrapped = ((column % VOLUME) + VOLUME) % VOLUME;
    return d.u32(wrapped.y * VOLUME + wrapped.x);
  };
  const within = (local: d.v2i) => {
    'use gpu';
    return local.x >= 0 && local.y >= 0 && local.x < VOLUME && local.y < VOLUME;
  };
  /** The place a world column's fluids are kept in while it is out of the window. */
  const keptOf = (column: d.v2i) => {
    'use gpu';
    const wrapped = ((column % KEPT) + KEPT) % KEPT;
    return d.u32(wrapped.y * KEPT + wrapped.x);
  };
  /** A cell of level 0's map by a column's place in the window, which the map holds 64 columns past. */
  const mapped = (local: d.v2i) => {
    'use gpu';
    return d.u32((local.y + MARGIN) * SPAN + local.x + MARGIN);
  };
  /** The slot of the water of a world column's tile, in the window by its least tile `corner`, `half` 0 for the old window and 1 for this one. */
  const poolOf = (column: d.v2i, corner: d.v2i, half: number) => {
    'use gpu';
    const tile = std.bitShiftRight(column, d.vec2u(4)) - corner;
    if (std.any(std.lt(tile, d.vec2i())) || std.any(std.ge(tile, d.vec2i(TILES)))) return d.u32(SHUT);
    const n = d.u32(half * TILES * TILES + tile.y * TILES + tile.x);
    return tiled.$.slots[n >>> 2][n & 3];
  };
  /** A world column's place in its tile's slot. */
  const inTile = (column: d.v2i) => {
    'use gpu';
    return d.u32((column.y & (SIDE - 1)) * SIDE + (column.x & (SIDE - 1)));
  };
  /** The ground of a column by its place in the window. */
  const groundAt = (local: d.v2i) => {
    'use gpu';
    return d.f32(grounds.$[local.y * VOLUME + local.x]);
  };
  /** The place about the window of the tile of a world column just past its edge. */
  const ringAt = (column: d.v2i) => {
    'use gpu';
    const tile = std.bitShiftRight(column, d.vec2u(4)) - std.bitShiftRight(cornerOf(), d.vec2u(4)) + 1;
    return d.u32(tile.y * AROUND + tile.x);
  };
  /** The column across side `side` of a column at `local` in its tile, as a place in its own tile. */
  const acrossOf = (local: d.v2i, side: number) => {
    'use gpu';
    const next = local + SIDES.$[side];
    return d.u32((next.y & (SIDE - 1)) * SIDE + (next.x & (SIDE - 1)));
  };

  /** The water at rest over a column of the window, as the generator left it: its still water over the land and lava. */
  const restAt = (local: d.v2i, ground: number, lava: number) => {
    'use gpu';
    const top = stills.$[mapped(local)];
    return std.select(d.f32(0), std.max(stillOf(top) - ground - lava, 0), top > 0);
  };

  /**
   * The thread's column: the world column its slot holds while the window stands where it does,
   * then that column's place in the window.
   */
  const threadOf = (id: d.v3u) => {
    'use gpu';
    const corner = cornerOf();
    const local = (((d.vec2i(id.xy) - corner) % VOLUME) + VOLUME) % VOLUME;
    return d.vec4i(corner + local, local);
  };

  /**
   * Takes each slot whose column left the window for the one that came in: the column leaving
   * writes its water into its tile's slot in the pools, if it has one, and the column coming in
   * takes its tile's, or else the generator's still water over the land as it was.
   */
  const admit = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= VOLUME || id.y >= VOLUME) return;
      if (id.x === 0 && id.y === 0) depth.$[VOLUME * VOLUME] = d.vec4f(d.vec2f(cornerOf()), 0, 0);
      const thread = threadOf(id);
      const slot = id.y * VOLUME + id.x;
      const leaving = Cell(cell.$[slot]);
      if (std.all(std.eq(leaving.owner, thread.xy))) return;
      // The column leaving keeps its lava, and the one coming in takes back what it kept, if it
      // was here before, else a crater's lake
      if ((leaving.flags & OWNED) !== 0) {
        keep.$[keptOf(leaving.owner)] = Kept({ owner: leaving.owner, lava: leaving.lava, melt: leaving.melt, kept: 1 });
        const out = poolOf(leaving.owner, tiled.$.before, 0);
        if (out !== SHUT) pool.$[out * COLUMNS + inTile(leaving.owner)] = leaving.water;
        // The tile it leaves for takes its flows with its depths
        const gone = std.bitShiftRight(leaving.owner, d.vec2u(4)) - tiled.$.before;
        if (std.all(std.ge(gone, d.vec2i())) && std.all(std.lt(gone, d.vec2i(TILES)))) {
          const m = d.u32(gone.y * TILES + gone.x);
          const index = tiled.$.leaving[m >>> 2][m & 3];
          if (index !== SHUT) flowed.$[index * COLUMNS + inTile(leaving.owner)] = d.vec4f(leaving.waterOut);
        }
      }
      const kept = Kept(keep.$[keptOf(thread.xy)]);
      const back = kept.kept === 1 && std.all(std.eq(kept.owner, thread.xy));
      const ground = groundAt(thread.zw);
      const off = volcanoNear(d.vec2f(thread.xy) + 0.5);
      let flags = d.u32(OWNED);
      if (off < HOT) flags |= HEATED;
      if (off < LAKE.reach) flags |= LAKED;
      const lava = std.select(std.select(d.f32(0), LAKE.depth, off < LAKE.reach), kept.lava, back);
      // What the tile holds, or where it holds none of its own, the generator's still water at its
      // surface over the land; an awake tile's flows come with it
      const into = poolOf(thread.xy, tiled.$.after, 1);
      let water = restAt(thread.zw, ground, lava);
      if (into !== SHUT) water = pool.$[into * COLUMNS + inTile(thread.xy)];
      const tile = std.bitShiftRight(thread.xy, d.vec2u(4)) - tiled.$.after;
      const n = d.u32(tile.y * TILES + tile.x);
      const woke = tiled.$.awake[n >>> 2][n & 3];
      let waterOut = d.vec4f();
      if (woke !== SHUT) waterOut = d.vec4f(flowed.$[woke * COLUMNS + inTile(thread.xy)]);
      const melt = std.select(std.select(d.f32(0), 1, lava > 0), kept.melt, back);
      depth.$[slot] = d.vec4f(water, lava, melt, 0);
      cell.$[slot] = Cell({
        owner: thread.xy,
        water,
        lava,
        waterOut,
        lavaOut: d.vec4f(),
        rock: 0,
        built: 0,
        seen: ground,
        flags,
        heat: 0,
        drift: d.vec2f(),
        top: 0,
        churn: 0,
        glow: 0,
        melt,
        melted: 0,
        embers: 0,
      });
    }),
  });

  /**
   * Writes the water of tiles in the window into their slots, a workgroup to a tile, so what the
   * levels lay from a slot is what the window holds, and its water at rest beside it.
   */
  const store = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [COLUMNS], in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex } })(({ wid, lid }) => {
      'use gpu';
      if (wid.x >= storing.$.count) return;
      const tile = storing.$.tiles[wid.x];
      const column = tile.xy * SIDE + d.vec2i(d.i32(lid & (SIDE - 1)), d.i32(lid >>> 4));
      const slot = slotOf(column);
      if (std.any(std.ne(cell.$[slot].owner, column))) return;
      pool.$[d.u32(tile.z) * COLUMNS + lid] = cell.$[slot].water;
      const local = column - cornerOf();
      pool.$[RESTS + d.u32(tile.z) * COLUMNS + lid] = restAt(local, groundAt(local), cell.$[slot].lava);
    }),
  });

  /**
   * Marks each tile of the window whose water is not at rest, by more than a film, and each that
   * holds water, a workgroup to a tile.
   */
  const differ = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [COLUMNS], in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex } })(({ wid, lid }) => {
      'use gpu';
      if (wid.x >= TILES * TILES) return;
      const local = d.vec2i(d.i32(wid.x % TILES), d.i32(std.intdiv(wid.x, TILES))) * SIDE + d.vec2i(d.i32(lid & (SIDE - 1)), d.i32(lid >>> 4));
      const here = held.$[slotOf(cornerOf() + local)];
      if (std.abs(here.water - restAt(local, groundAt(local), here.lava)) > WET) std.atomicOr(marking.$, 1);
      if (here.water > WET) std.atomicOr(marking.$, 2);
      std.workgroupBarrier();
      if (lid !== 0) return;
      const marked = std.atomicLoad(marking.$);
      const bit = d.u32(1) << (wid.x & 31);
      if ((marked & 1) !== 0) std.atomicOr(activity.$[WINDOWED + (wid.x >>> 5)], bit);
      if ((marked & 2) !== 0) std.atomicOr(activity.$[WINDOWED + 2 + (wid.x >>> 5)], bit);
    }),
  });

  /** Copies the depths and grounds of the columns about the probed column for the CPU to read back. */
  const probe = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [PROBED, PROBED], in: { id: d.builtin.localInvocationId } })(({ id }) => {
      'use gpu';
      const corner = probeAt.$ - d.i32(PROBED / 2);
      if (id.x === 0 && id.y === 0) probed.$[0] = d.vec4f(d.vec2f(corner), 0, 0);
      const column = corner + d.vec2i(id.xy);
      const local = column - cornerOf();
      const at = 1 + id.y * PROBED + id.x;
      if (within(local)) probed.$[at] = d.vec4f(depth.$[slotOf(column)].xyz, groundAt(local));
      else probed.$[at] = d.vec4f(-1, 0, 0, 0);
    }),
  });

  /** Sets each column's flows out from how far its surfaces stand over its neighbours'. */
  const flow = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= VOLUME || id.y >= VOLUME) return;
      const thread = threadOf(id);
      const slot = id.y * VOLUME + id.x;
      const here = Cell(cell.$[slot]);
      const ground = groundAt(thread.zw);
      // Lava stiffens as it cools, flowing less and holding a steeper slope
      const runny = std.smoothstep(SOLID, 0.8, here.melt);
      const holds = std.mix(STIFF.holds, RUNNY.holds, runny);
      const pull = std.mix(STIFF.pull, RUNNY.pull, runny);
      const film = std.mix(STIFF.film, RUNNY.film, runny);
      let falls = d.vec4f();
      let slides = d.vec4f();
      let around = d.f32(0);
      // Past the window's edge an awake tile trades water with it as a column of the window would;
      // an untouched tile wholly the sea stands at its level, giving and taking water; anything
      // else holds still, a wall to the window's water and lava, which a head across it wakes
      let fed = d.vec4f();
      let open = d.vec4f();
      let waits = d.vec4f();
      let wakes = d.u32(0);
      const top = ground + here.lava + here.water;
      const own = std.bitShiftRight(thread.zw, d.vec2u(4));
      const ownAt = d.u32(own.y * TILES + own.x);
      const offHere = ((ringed.$.edited[ownAt >>> 5] >>> (ownAt & 31)) & 1) !== 0 || std.abs(here.water - restAt(thread.zw, ground, here.lava)) > WET;
      for (let side = 0; side < 4; side++) {
        const next = thread.zw + SIDES.$[side];
        const mask = d.vec4f(d.f32(side === 0), d.f32(side === 1), d.f32(side === 2), d.f32(side === 3));
        if (!within(next)) {
          const n = ringAt(thread.xy + SIDES.$[side]);
          const past = ringed.$.codes[n];
          const land = d.f32(heightOf(map.$[mapped(next)]));
          const at = inTile(thread.xy + SIDES.$[side]);
          if (past.x < AWAKE) {
            falls += mask * (top - bed.$[past.x * COLUMNS + at] - pool.$[past.y * COLUMNS + at]);
            open += mask;
          } else if (past.x === WAITING) {
            waits += mask;
          } else if (past.x === UNTOUCHED && ringSea.$[n] !== 0) {
            fed += mask;
            open += mask;
            falls += mask * (top - std.max(LEVEL, land));
          } else {
            const still = stills.$[mapped(next)];
            let other = std.select(land, std.max(stillOf(still), land), still > 0);
            let offThere = past.z !== 0;
            if (past.y !== SHUT) {
              const there = pool.$[past.y * COLUMNS + at];
              other = land + there;
              offThere = offThere || std.abs(there - pool.$[RESTS + past.y * COLUMNS + at]) > WET;
            }
            if (offHere || offThere) {
              if ((here.water > WET && top > other + WAKE_HEAD) || (other > land + WET && other > top + WAKE_HEAD)) wakes |= d.u32(1) << d.u32(side);
            }
          }
          continue;
        }
        open += mask;
        // A neighbour's members this phase does not write, while its own thread writes the rest
        const there = slotOf(thread.xy + SIDES.$[side]);
        const beside = groundAt(next);
        around += cell.$[there].heat;
        const fall = top - (beside + cell.$[there].lava + cell.$[there].water);
        const slide = ground + here.lava - (beside + cell.$[there].lava);
        falls += mask * fall;
        slides += mask * ((std.abs(slide) - holds) * std.sign(slide));
      }
      const flows = (here.waterOut * KEEPS + falls * (STEP * PULL)) * open;
      const waterOut = std.max(flows, d.vec4f());
      for (let side = 0; side < 4; side++) {
        const n = ringAt(thread.xy + SIDES.$[side]);
        if ((wakes & (d.u32(1) << d.u32(side))) !== 0) std.atomicOr(activity.$[AWAKE * 2 + (n >>> 5)], d.u32(1) << (n & 31));
      }
      const lavaOut = std.max(here.lavaOut * LAVA_KEEPS + slides * (STEP * PULL * pull), d.vec4f());
      // No column gives more than it holds, nor lava its film; the sea gives as much as is drawn
      cell.$[slot].waterOut = waterOut * std.min(1, here.water / std.max(std.dot(waterOut, d.vec4f(STEP)), 1e-6)) + std.min(flows, d.vec4f()) * fed + here.waterOut * waits;
      cell.$[slot].lavaOut = lavaOut * std.min(1, std.max(here.lava - film, 0) / std.max(std.dot(lavaOut, d.vec4f(STEP)), 1e-6));
      cell.$[slot].melted = here.melt;
      cell.$[slot].top = top;
      // Lava glows where it lies, as hot as it is, and the glow spreads, fading a share with each
      // column it crosses
      const source = std.max(std.min(here.lava, 1) * here.melt, here.embers * EMBERS.glow);
      cell.$[slot].glow = std.mix(here.heat, std.max(source, around * (SPREADS / 4)), 0.2);
    }),
  });

  /** Tells the CPU of a cell of glass or rock, or a burned column. */
  const tell = (at: d.v3i, kind: number) => {
    'use gpu';
    const n = std.atomicAdd(told.$.written, 1);
    told.$.items[n % RING] = d.vec4i(at, kind);
  };

  /**
   * Moves the fluids along the flows with the lava's heat, keeps the crater lakes full and molten,
   * adds the pours, cools lava and sets it to rock, to glass where it meets water, burns what hot
   * lava reaches.
   */
  const move = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= VOLUME || id.y >= VOLUME) return;
      const thread = threadOf(id);
      const slot = id.y * VOLUME + id.x;
      const here = Cell(cell.$[slot]);
      const ground = groundAt(thread.zw);
      let water = here.water - STEP * std.dot(here.waterOut, d.vec4f(1));
      let lava = here.lava - STEP * std.dot(here.lavaOut, d.vec4f(1));
      // The lava's heat, as heat times depth, goes with it
      let heat = lava * here.melt;
      const top = ground + here.lava + here.water;
      let falling = d.f32(0);
      for (let side = 0; side < 4; side++) {
        if (!within(thread.zw + SIDES.$[side])) {
          const past = ringed.$.codes[ringAt(thread.xy + SIDES.$[side])];
          if (past.x < AWAKE) water += STEP * along(flowed.$[past.x * COLUMNS + inTile(thread.xy + SIDES.$[side])], side ^ 1);
          // The flow held across a waiting tile's face stays here
          if (past.x === WAITING) water += STEP * along(here.waterOut, side);
          continue;
        }
        // A neighbour's flow towards this column runs along the opposite side; flows and tops are
        // the members this phase does not write
        const there = slotOf(thread.xy + SIDES.$[side]);
        const inflow = along(cell.$[there].waterOut, side ^ 1);
        water += STEP * inflow;
        falling += inflow * std.max(cell.$[there].top - top - CHURNS.drop, 0);
        const coming = STEP * along(cell.$[there].lavaOut, side ^ 1);
        lava += coming;
        heat += coming * cell.$[there].melted;
      }
      // Lava poured or welling in a lake comes molten
      let welled = d.f32(0);
      for (let n = d.u32(0); n < poured.$.count; n++) {
        const pour = poured.$.items[n];
        const off = d.vec2f(thread.xy - pour.at);
        if (std.dot(off, off) > pour.reach * pour.reach) continue;
        water += STEP * pour.water;
        if (pour.hot === 0 || (here.flags & HEATED) !== 0) welled += STEP * pour.lava;
      }
      const laked = (here.flags & LAKED) !== 0;
      if (laked) welled += std.max(std.min(LAKE.depth - lava, STEP * LAKE.rate), 0);
      lava += welled;
      heat += welled;
      if (water < WET) water -= STEP * DRIES;
      water = std.max(water, 0);
      lava = std.max(lava, 0);
      // A lake stays molten; other lava cools, its thin edges faster
      let melt = std.saturate(heat / std.max(lava, 1e-6));
      if (laked) melt = 1;
      else melt = std.max(melt - STEP * (COOLS.base + COOLS.thin / (lava + 0.1)), 0);

      let flags = here.flags;
      let rock = here.rock;
      let embers = std.max(here.embers - STEP / EMBERS.seconds, 0);
      // The ground rose under the column by the rock it told of, or by a block set in it
      let built = std.max(here.built - std.max(ground - here.seen, 0), 0);
      if (lava > WET && water > WET) {
        const set = std.min(lava, STEP * QUENCH);
        lava -= set;
        rock += set;
        water = std.max(water - set * BOILS, 0);
      }
      if (rock >= 1) {
        tell(d.vec3i(thread.x, d.i32(ground + built), thread.y), Event.glass);
        rock -= 1;
        built += 1;
      }
      // Lava cooled to set turns to rock: a cell for each whole cell of it, a thin sheet the
      // ground's top
      if (lava > WET && melt < SOLID) {
        const cells = d.i32(lava + 0.5);
        if (cells === 0) tell(d.vec3i(thread.x, d.i32(ground + built) - 1, thread.y), Event.cool);
        for (let up = d.i32(0); up < std.min(cells, 4); up++) tell(d.vec3i(thread.x, d.i32(ground + built) + up, thread.y), Event.cool);
        built += d.f32(cells);
        lava = 0;
        melt = 0;
        embers = 1;
      }
      if (lava > BURNS.deep && melt > BURNS.hot && (flags & BURNT) === 0) {
        tell(d.vec3i(thread.x, d.i32(ground), thread.y), Event.burn);
        flags |= BURNT;
      }
      cell.$[slot].water = water;
      cell.$[slot].lava = lava;
      cell.$[slot].rock = rock;
      cell.$[slot].built = built;
      cell.$[slot].seen = ground;
      cell.$[slot].flags = flags;
      cell.$[slot].heat = here.glow;
      cell.$[slot].melt = melt;
      cell.$[slot].embers = embers;
      std.textureStore(warming.$, id.xy, d.vec4f(here.glow, ground + lava, 0, 1));
      cell.$[slot].drift = (here.waterOut.xz - here.waterOut.yw) / std.max(water, 0.25);
      cell.$[slot].churn = std.mix(here.churn, falling, CHURNS.follows);
      depth.$[slot] = d.vec4f(water, lava, melt, here.churn);
    }),
  });

  /** Gives each awake tile that just woke with no flows of its own still ones, once, before the frame's steps. */
  const prime = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [COLUMNS], in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex } })(({ wid, lid }) => {
      'use gpu';
      if (far.$.tiles[wid.x].fresh !== FRESH) return;
      flowed.$[wid.x * COLUMNS + lid] = d.vec4f();
    }),
  });

  /** Finds which tiles about the window are wholly the generator's sea, a workgroup to a tile. */
  const seaRing = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [COLUMNS], in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex } })(({ wid, lid }) => {
      'use gpu';
      if (wid.x >= AROUND * AROUND) return;
      const tile = d.vec2i(d.i32(wid.x % AROUND), d.i32(std.intdiv(wid.x, AROUND))) - 1;
      const local = tile * SIDE + d.vec2i(d.i32(lid & (SIDE - 1)), d.i32(lid >>> 4));
      const at = mapped(local);
      if (stills.$[at] !== SEA || heightOf(map.$[at]) >= SEA) std.atomicOr(marking.$, 1);
      std.workgroupBarrier();
      if (lid === 0) ringSea.$[wid.x] = std.select(d.u32(1), d.u32(0), std.atomicLoad(marking.$) !== 0);
    }),
  });

  /**
   * Sets the flows of the awake tiles' columns as `flow` sets the window's, a workgroup to a tile:
   * across a side, another awake tile and the window trade water, an untouched tile wholly the sea
   * gives and takes it, and anything else is a wall, which a head across it from either side
   * wakes. Marks the sides with a head and a face crossed fast.
   */
  const farFlow = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [COLUMNS], in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex } })(({ wid, lid }) => {
      'use gpu';
      const me = Awake(far.$.tiles[wid.x]);
      if (me.slot === SHUT) return;
      const local = d.vec2i(d.i32(lid & (SIDE - 1)), d.i32(lid >>> 4));
      const column = me.tile * SIDE + local;
      const water = pool.$[me.slot * COLUMNS + lid];
      const top = bed.$[wid.x * COLUMNS + lid] + water;
      const seas = seaSides.$[wid.x];
      // The generator's own disagreements are no head: one side or the other must be off its rest
      const offHere = (me.edited & EDITED) !== 0 || std.abs(water - pool.$[RESTS + me.slot * COLUMNS + lid]) > WET;
      let falls = d.vec4f();
      let fed = d.vec4f();
      let open = d.vec4f();
      let waits = d.vec4f();
      let marks = d.u32(0);
      for (let side = 0; side < 4; side++) {
        const mask = d.vec4f(d.f32(side === 0), d.f32(side === 1), d.f32(side === 2), d.f32(side === 3));
        const next = local + SIDES.$[side];
        const inside = next.x >= 0 && next.y >= 0 && next.x < SIDE && next.y < SIDE;
        const past = std.select(me.sides[side], wid.x, inside);
        const at = acrossOf(local, side);
        if (past < AWAKE) {
          falls += mask * (top - bed.$[past * COLUMNS + at] - pool.$[far.$.tiles[past].slot * COLUMNS + at]);
          open += mask;
        } else if (past === WINDOW) {
          const beside = column + SIDES.$[side];
          const there = held.$[slotOf(beside)];
          falls += mask * (top - groundAt(beside - cornerOf()) - there.lava - there.water);
          open += mask;
        } else if (past === WAITING) {
          waits += mask;
        } else {
          const edge = rim.$[wid.x * 4 * SIDE + d.u32(side) * SIDE + d.u32(std.select(local.x, local.y, side < 2))];
          if (past === UNTOUCHED && ((seas >>> d.u32(side)) & 1) !== 0) {
            fed += mask;
            open += mask;
            falls += mask * (top - std.max(LEVEL, edge.x));
          } else {
            let other = edge.y;
            let offThere = ((me.edited >>> d.u32(side)) & 1) !== 0;
            const slot = me.slots[side];
            if (slot !== SHUT) {
              const there = pool.$[slot * COLUMNS + at];
              other = edge.x + there;
              offThere = offThere || std.abs(there - pool.$[RESTS + slot * COLUMNS + at]) > WET;
            }
            if (offHere || offThere) {
              if ((water > WET && top > other + WAKE_HEAD) || (other > edge.x + WET && other > top + WAKE_HEAD)) marks |= d.u32(1) << d.u32(side);
            }
          }
        }
      }
      const was = flowed.$[wid.x * COLUMNS + lid];
      const flows = (was * KEEPS + falls * (STEP * PULL)) * open;
      const out = std.max(flows, d.vec4f());
      const flux = out * std.min(1, water / std.max(std.dot(out, d.vec4f(STEP)), 1e-6)) + std.min(flows, d.vec4f()) * fed + was * waits;
      flowed.$[wid.x * COLUMNS + lid] = d.vec4f(flux);
      const fastest = std.max(std.max(std.abs(flux.x), std.abs(flux.y)), std.max(std.abs(flux.z), std.abs(flux.w)));
      if (fastest > FLUX) marks |= FLOWING;
      if (marks !== 0) std.atomicOr(marking.$, marks);
      std.workgroupBarrier();
      if (lid !== 0) return;
      const marked = std.atomicLoad(marking.$);
      if (marked !== 0) std.atomicOr(activity.$[wid.x * 2 + 1], marked);
    }),
  });

  /**
   * Moves the awake tiles' water along their flows, as `move` moves the window's, and adds the
   * most a depth moved to its tile's sum; water coming in fast from the window marks it.
   */
  const farMove = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [COLUMNS], in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex } })(({ wid, lid }) => {
      'use gpu';
      const me = Awake(far.$.tiles[wid.x]);
      if (me.slot === SHUT) return;
      const local = d.vec2i(d.i32(lid & (SIDE - 1)), d.i32(lid >>> 4));
      const column = me.tile * SIDE + local;
      const was = pool.$[me.slot * COLUMNS + lid];
      let water = was - STEP * std.dot(flowed.$[wid.x * COLUMNS + lid], d.vec4f(1));
      let coming = d.f32(0);
      for (let side = 0; side < 4; side++) {
        const next = local + SIDES.$[side];
        const inside = next.x >= 0 && next.y >= 0 && next.x < SIDE && next.y < SIDE;
        const past = std.select(me.sides[side], wid.x, inside);
        if (past < AWAKE) water += STEP * along(flowed.$[past * COLUMNS + acrossOf(local, side)], side ^ 1);
        // The flow held across a waiting tile's face stays here
        else if (past === WAITING) water += STEP * along(flowed.$[wid.x * COLUMNS + lid], side);
        else if (past === WINDOW) {
          const inflow = along(held.$[slotOf(column + SIDES.$[side])].waterOut, side ^ 1);
          water += STEP * inflow;
          coming = std.max(coming, inflow);
        }
      }
      // The water poured on its columns, as the window's take it
      for (let n = d.u32(0); n < poured.$.count; n++) {
        const pour = poured.$.items[n];
        const off = d.vec2f(column - pour.at);
        if (std.dot(off, off) <= pour.reach * pour.reach) water += STEP * pour.water;
      }
      if (water < WET) water -= STEP * DRIES;
      water = std.max(water, 0);
      pool.$[me.slot * COLUMNS + lid] = water;
      std.atomicMax(stirring.$, std.bitcastF32toU32(std.abs(water - was)));
      if (coming > FLUX) std.atomicOr(marking.$, FLOWING);
      if (std.abs(water - pool.$[RESTS + me.slot * COLUMNS + lid]) > WET) std.atomicOr(marking.$, DIFFERS);
      std.workgroupBarrier();
      if (lid !== 0) return;
      const most = std.bitcastU32toF32(std.atomicLoad(stirring.$));
      std.atomicAdd(activity.$[wid.x * 2], d.u32(std.min(most, 10) * MILLIONTHS));
      const marked = std.atomicLoad(marking.$);
      if (marked !== 0) std.atomicOr(activity.$[wid.x * 2 + 1], marked);
    }),
  });

  /** The ground, water and lava of a world column in the window; a ground of -1 outside it. */
  const columnAt = (column: d.v2i) => {
    'use gpu';
    const local = column - cornerOf();
    if (!within(local)) return d.vec3f(-1, 0, 0);
    const there = held.$[slotOf(column)];
    return d.vec3f(groundAt(local), there.water, there.lava);
  };

  /** The warm light lava casts on a point near it, fading with the height over the lava's top. */
  const warmthAt = (point: d.v3f) => {
    'use gpu';
    if (!within(d.vec2i(std.floor(point.xz)) - cornerOf())) return d.vec3f();
    const there = std.textureSampleLevel(warmed.$, wrapping.$, point.xz / VOLUME, 0);
    const over = std.max(point.y - there.y, 0);
    return WARMTH * (there.x / (1 + over * over * 0.04));
  };

  /**
   * About a corner where four columns meet, the highest surface of the fluid over those that hold
   * it, so water spills over a step's lip rather than dipping under it, their mean depth, water's
   * drift and churn or lava's heat, and how many hold it. Water standing over `under` is left
   * out unless `under` less a fall's height, the water about the corner's own surface, stands over
   * its ground: water over a ledge is a fall's lip, a slope down one body of water is not.
   * Past the window's edge the far water, as level 0 lays it, counts towards the highest and how
   * many, so the window's edge meets the far water's tops.
   */
  const aroundCorner = (corner: d.v2i, lava: boolean, under: number) => {
    'use gpu';
    let top = d.f32(-1e9);
    let sums = d.vec4f();
    let melt = d.f32(0);
    let wet = d.f32(0);
    let past = d.f32(0);
    for (let n = 0; n < 4; n++) {
      const column = corner - d.vec2i(n & 1, n >> 1);
      const local = column - cornerOf();
      if (!within(local)) {
        const word = map.$[WATERS + mapped(local)];
        if (!lava && wetOf(word) && surfaceOf(word) <= under) {
          top = std.max(top, surfaceOf(word));
          past += 1;
        }
        continue;
      }
      const there = held.$[slotOf(column)];
      const amount = std.select(there.water, there.lava, lava);
      const surface = groundAt(local) + there.lava + std.select(there.water, d.f32(0), lava);
      if (amount > WET && (surface <= under || (!lava && under - FALL > groundAt(local) + there.lava))) {
        top = std.max(top, surface);
        sums += d.vec4f(amount, there.churn, there.drift);
        melt += there.melt;
        wet += 1;
      }
    }
    const mean = 1 / std.max(wet, 1);
    return Around({ top, deep: sums.x * mean, churn: sums.y * mean, drift: sums.zw * mean, melt: melt * mean, wet: wet + past });
  };

  /** The corner of the quad over a column the fluid covers, and whether it covers it. */
  const quadOf = (vertexIndex: number, lava: boolean) => {
    'use gpu';
    const quad = std.intdiv(vertexIndex, 6);
    const column = d.vec2i(d.i32(quad % VOLUME), d.i32(std.intdiv(quad, VOLUME))) + cornerOf();
    const there = columnAt(column);
    const covered = std.select(there.y, there.z, lava) > WET;
    return d.vec3i(column + QUAD.$[vertexIndex % 6], d.i32(covered));
  };

  /** The water's surface: a quad over each column that holds water, a corner's normal across its neighbours. */
  const waveAt = (vertexIndex: number) => {
    'use gpu';
    const corner = quadOf(vertexIndex, false);
    if (corner.z === 0) return Wave({ position: NOWHERE, near: d.vec3f(), normal: d.vec3f(0, 1, 0), deep: 0, drift: d.vec2f(), churn: 0 });
    const own = columnAt(corner.xy - QUAD.$[vertexIndex % 6]);
    // Surfaces a fall's height over this column's are a fall's foot or lip: the water does not join them
    const under = own.x + own.y + own.z + FALL;
    const here = aroundCorner(corner.xy, false, under);
    let heights = d.vec4f();
    for (let side = 0; side < 4; side++) {
      const there = aroundCorner(corner.xy + SIDES.$[side], false, under);
      heights += d.vec4f(d.f32(side === 0), d.f32(side === 1), d.f32(side === 2), d.f32(side === 3)) * std.select(here.top, there.top, there.wet > 0);
    }
    const world = d.vec3f(d.f32(corner.x), here.top, d.f32(corner.y));
    const view = cameras.current.$;
    // The far water past the window's edge runs nowhere: the drift, with its white water and carried
    // ripples, fades out over the outermost columns so the two meet without a line
    const local = corner.xy - cornerOf();
    const edge = std.min(std.min(local.x, local.y), std.min(VOLUME - local.x, VOLUME - local.y));
    return Wave({
      position: view.viewProjection * d.vec4f(world, 1),
      near: world - view.position,
      normal: d.vec3f(heights.y - heights.x, 2, heights.w - heights.z),
      deep: here.deep,
      drift: here.drift * std.saturate(d.f32(edge) / EDGE_RUNS),
      churn: here.churn,
    });
  };

  /** The lava's surface: a quad over each column that holds lava. */
  const flowAt = (vertexIndex: number) => {
    'use gpu';
    const corner = quadOf(vertexIndex, true);
    if (corner.z === 0) return Flow({ position: NOWHERE, world: d.vec3f(), near: d.vec3f(), melt: 0 });
    const around = aroundCorner(corner.xy, true, d.f32(1e9));
    const world = d.vec3f(d.f32(corner.x), around.top, d.f32(corner.y));
    const view = cameras.current.$;
    return Flow({ position: view.viewProjection * d.vec4f(world, 1), world, near: world - view.position, melt: around.melt });
  };

  /**
   * Lava: a crust drifting over a glow that shows through its cracks and lights itself. Hot lava
   * runs bright between thin plates; as it cools the plates darken and close until only faint
   * seams glow, and the edges, thinnest, go first.
   */
  const lavaPixel = (flow: d.Infer<typeof Flow>) => {
    'use gpu';
    const normal = std.normalize(std.cross(std.dpdy(flow.near), std.dpdx(flow.near)));
    const hot = std.smoothstep(SOLID, 1, flow.melt);
    const drift = d.vec2f(time.$ * DRIFT, time.$ * DRIFT * 0.6) * hot;
    // Plates of crust a cell or two across, warped a little, split by seams that widen where the
    // flow pulls them apart and close as it cools
    const warp = d.vec2f(perlin2d.sample(flow.world.xz * 0.3 + drift), perlin2d.sample(flow.world.xz * 0.3 + 17.1 - drift)) * 0.6;
    const seam = seamAt(flow.world.xz * 0.6 + warp + drift);
    const widen = (0.03 + 0.17 * hot) * (0.6 + 0.4 * std.saturate(perlin2d.sample(flow.world.xz * 0.15 - drift) + 0.5));
    // A cooling seam's glow comes and goes along it
    const fades = std.smoothstep(-0.45, 0.15, perlin2d.sample(flow.world.xz * 0.45 + 31.7));
    const cracks = (1 - std.smoothstep(0, widen, seam)) * std.mix(fades, 1, hot * hot);
    const pulse = 0.75 + 0.25 * perlin2d.sample(flow.world.xz * 0.2 + time.$ * 0.4);
    const material = materials.matte(std.mix(COLD, CRUST, hot));
    material.roughness = std.mix(0.9, 0.75, hot);
    material.occlusion = terrain.shelterAt(flow.world + d.vec3f(0, 0.5, 0), d.f32(1));
    // The freshest lava glows through its plates too
    const blaze = std.mix(GLOW, BLAZE, cracks * cracks * hot);
    material.emission = blaze * (cracks * pulse * (0.04 + 0.96 * hot * hot)) + GLOW * (0.01 * std.pow(hot, 4));
    return Seen({ color: d.vec4f(shading.shade(material, shading.pointAt(flow.world, std.faceForward(normal, std.neg(normal), flow.near))), 1) });
  };

  const eventReader = readback.create(root, events, { bytes: true, hz: 20, decode: (bytes) => new Int32Array(bytes.slice(0)) });
  const depthReader = readback.create(root, depths, { bytes: true, hz: 10, decode: (bytes) => new Float32Array(bytes.slice(0)) });
  const probeReader = readback.create(root, probes, { bytes: true, decode: (bytes) => new Float32Array(bytes.slice(0)) });
  /** The events read so far, the depths last read and the pours running. */
  let seen = 0;
  let read: Float32Array | undefined;
  let near: Float32Array | undefined;
  let churned: { x: number; z: number; churn: number }[] = [];

  /** The columns churned enough to spray in a read of the depths, the hardest first. */
  const churnedIn = (depths: Float32Array) => {
    const origin = terrain.origins[0]!;
    const [cornerX, cornerZ] = [origin.x + MARGIN, origin.y + MARGIN];
    const found: { x: number; z: number; churn: number }[] = [];
    for (let slot = 0; slot < VOLUME * VOLUME; slot++) {
      const churn = depths[slot * 4 + 3]!;
      if (churn < SPRAYS || depths[slot * 4]! < WET) continue;
      // A slot holds the column of the window that wraps to it
      const x = cornerX + (((((slot % VOLUME) - cornerX) % VOLUME) + VOLUME) % VOLUME);
      const z = cornerZ + ((((Math.floor(slot / VOLUME) - cornerZ) % VOLUME) + VOLUME) % VOLUME);
      found.push({ x: x + 0.5, z: z + 0.5, churn });
    }
    return found.sort((a, b) => b.churn - a.churn).slice(0, SPRAYING);
  };
  const running: Running[] = [];

  /** The window's least tile when it last took its columns. */
  let corner: [number, number] | undefined;
  const tileSlots = new Uint32Array(2 * TILES * TILES);
  const stats = { claimed: 0, refused: 0, woken: 0, slept: 0, released: 0, awake: 0, stepping: 0 };
  /** The tiles to write into their slots this frame, by key, and the list the GPU takes. */
  const writes = new Set<number>();
  const stored = Array.from({ length: TILES * TILES }, () => d.vec4i());

  const activityReader = readback.create(root, packets, { bytes: true, decode: (bytes) => new Uint32Array(bytes.slice(0)) });
  /**
   * Each awake index's tile by key, or -1 where it is free, whether its bed is in, whether the
   * window handed it flows, how many packets in a row it was quiet, how far its depths moved since
   * its words were last laid, and its generation, which changes whenever its entry does; each
   * awake tile's index by key; what the GPU takes of them and of the tiles about the window, and
   * the awake index of each tile coming into the window and of each leaving it.
   */
  const awakeKeys = new Array<number>(AWAKE).fill(-1);
  const ready = new Uint8Array(AWAKE);
  const handed = new Uint8Array(AWAKE);
  const quiet = new Uint8Array(AWAKE);
  const sinceLaid = new Float32Array(AWAKE);
  const generations = new Uint32Array(AWAKE);
  const awakeOf = new Map<number, number>();
  const farTiles = Array.from({ length: AWAKE }, () => ({ tile: d.vec2i(), slot: SHUT, fresh: 0, sides: d.vec4u(ASLEEP), slots: d.vec4u(SHUT), edited: 0 }));
  const ringCodes = Array.from({ length: AROUND * AROUND }, () => d.vec4u(ASLEEP, SHUT, 0, 0));
  const tileAwake = new Uint32Array(TILES * TILES).fill(SHUT);
  const tileLeaving = new Uint32Array(TILES * TILES).fill(SHUT);
  /** Whether the awake tiles changed since the GPU last took them, the indices it steps, the frames so far and the window's moves. */
  let farChanged = false;
  let high = 0;
  let frames = 0;
  let moves = 0;
  /**
   * The packet the steps add to, and the one copied out and not yet read: the generations and
   * window moves as it began, and the frame it was copied out in. Frames to keep finding which
   * tiles about the window are the sea after it moves, while their maps fill.
   */
  let filling = { generations: generations.slice(), moves, frame: 0 };
  let copied: typeof filling | undefined;
  let packetAt = 0;
  /** Packets in a row each window tile with a slot was at rest with none beside it off its rest. */
  const calm = new Map<number, number>();
  let seaFrames = 0;
  const SEA_FRAMES = 30;

  /** The tiles waiting past the `AWAKE` awake at once. */
  const queue = new Set<number>();
  let serving = false;
  /** Wakes the waiting tiles into the free entries, nearest the eye first. */
  const serve = () => {
    while (queue.size > 0 && corner) {
      const free = awakeKeys.indexOf(-1);
      if (free < 0) return;
      const [cx, cz] = [corner[0] + TILES / 2, corner[1] + TILES / 2];
      let [nearest, near] = [-1, Infinity];
      for (const key of queue) {
        const [bx, bz] = placeOf(key);
        const away = Math.hypot(bx + 0.5 - cx, bz + 0.5 - cz);
        if (away < near) [nearest, near] = [key, away];
      }
      queue.delete(nearest);
      serving = true;
      wake(...placeOf(nearest));
      serving = false;
    }
  };
  const inWindow = (bx: number, bz: number) => !!corner && bx >= corner[0] && bz >= corner[1] && bx < corner[0] + TILES && bz < corner[1] + TILES;
  /**
   * Wakes the tile at `bx, bz` past the window, its bed and water laid at the next upload, and
   * returns its awake index; an awake tile asked again stays awake a second longer.
   */
  const wake = (bx: number, bz: number) => {
    const key = tileKey(bx, bz);
    if (inWindow(bx, bz)) return -1;
    const had = awakeOf.get(key);
    if (had !== undefined) {
      quiet[had] = 0;
      return had;
    }
    if (terrain.claimedOf(bx, bz) < 0 && !terrain.roomy) {
      stats.refused++;
      return -1;
    }
    // Past the budget a wake waits, its faces closed, until an entry sleeps; while any waits, a
    // free entry goes to the waiting tile nearest the eye
    const index = awakeKeys.indexOf(-1);
    if (index < 0 || (queue.size > 0 && !serving)) {
      queue.add(key);
      return -1;
    }
    queue.delete(key);
    awakeKeys[index] = key;
    ready[index] = 0;
    handed[index] = 0;
    quiet[index] = 0;
    sinceLaid[index] = 0;
    generations[index]!++;
    awakeOf.set(key, index);
    terrain.bed(bx, bz, index);
    farChanged = true;
    stats.woken++;
    return index;
  };
  const sleep = (index: number) => {
    const [bx, bz] = placeOf(awakeKeys[index]!);
    terrain.unbed(bx, bz, index);
    awakeOf.delete(awakeKeys[index]!);
    awakeKeys[index] = -1;
    farChanged = true;
    ready[index] = 0;
    generations[index]!++;
  };
  /** What lies past a tile's side, as `Awake.sides` gives it, and the slot of its water where it is not awake and has one. */
  const pastOf = (bx: number, bz: number): [number, number] => {
    if (inWindow(bx, bz)) return [WINDOW, SHUT];
    const index = awakeOf.get(tileKey(bx, bz));
    if (index !== undefined) return ready[index] ? [index, farTiles[index]!.slot] : [WAITING, SHUT];
    const slot = terrain.poolOf(bx, bz);
    if (slot >= 0) return [ASLEEP, slot];
    return [terrain.touched(bx, bz) ? ASLEEP : UNTOUCHED, SHUT];
  };
  /** The least and the most tile, by x then z, of the columns a pour reaches. */
  const spanOf = ({ at, reach }: Running) =>
    [Math.ceil(at[0] - reach), Math.ceil(at[1] - reach), Math.floor(at[0] + reach), Math.floor(at[1] + reach)].map((column) => Math.floor(column / SIDE));
  /** Whether water pours on the tile at `bx, bz`. */
  const sourced = (bx: number, bz: number) =>
    running.some((pour) => {
      const [x0, z0, x1, z1] = spanOf(pour);
      return pour.water > 0 && bx >= x0! && bx <= x1! && bz >= z0! && bz <= z1!;
    });
  /** Calls `each` with every tile a pour of water reaches. */
  const sourcedTiles = (pour: Running, each: (bx: number, bz: number) => unknown) => {
    if (pour.water <= 0) return;
    const [x0, z0, x1, z1] = spanOf(pour);
    for (let bz = z0!; bz <= z1!; bz++) for (let bx = x0!; bx <= x1!; bx++) each(bx, bz);
  };
  /**
   * Takes a packet: lays the tiles that moved far enough, wakes what a head asks for, and puts to
   * sleep the tiles quiet for `SLEEPS` packets in a row. An entry that changed since the packet
   * began, and the ring when the window moved, are dropped: a head stands until it is answered,
   * so the next packet asks again.
   */
  const keepAwake = (act: Uint32Array, packet: typeof filling) => {
    farChanged = true;
    for (let index = 0; index < high; index++) {
      if (!ready[index] || generations[index] !== packet.generations[index]) continue;
      const [bx, bz] = placeOf(awakeKeys[index]!);
      const moved = act[index * 2]! / MILLIONTHS;
      const marks = act[index * 2 + 1]!;
      // A head at a tile waiting for an entry keeps nothing awake: the tile asked, and the entry
      // it waits for is freed by a sleep
      const ways: [number, number][] = [[1, 0], [-1, 0], [0, 1], [0, -1]];
      let heads = marks & 15;
      ways.forEach(([dx, dz], side) => {
        if (queue.has(tileKey(bx + dx, bz + dz))) heads &= ~(1 << side);
      });
      let loud = (marks & FLOWING) !== 0 || heads !== 0 || terrain.bedding(index) || sourced(bx, bz);
      if (sinceLaid[index]! + moved >= LAYS_AT) {
        terrain.watered(bx, bz);
        sinceLaid[index] = 0;
        loud = true;
      } else sinceLaid[index]! += moved;
      ways.forEach(([dx, dz], side) => {
        if (marks & (1 << side)) wake(bx + dx, bz + dz);
      });
      quiet[index] = loud ? 0 : quiet[index]! + 1;
      if (quiet[index]! >= SLEEPS) {
        sleep(index);
        stats.slept++;
        // Back at rest, its slot goes back to the free list
        if ((marks & DIFFERS) === 0 && terrain.release(bx, bz)) stats.released++;
        else terrain.watered(bx, bz);
      }
    }
    if (!corner || packet.moves !== moves) return;
    // The window's tiles off their rest take slots, and those beside them that hold water; a
    // tile with a slot at rest, with none beside it off its rest, for `SLEEPS` packets gives it back
    const windowed = (from: number, n: number) => (act[from + (n >>> 5)]! >>> (n & 31)) & 1;
    const stirring = new Set<number>();
    for (let n = 0; n < TILES * TILES; n++) {
      if (!windowed(WINDOWED, n)) continue;
      const [tx, tz] = [corner[0] + (n % TILES), corner[1] + Math.floor(n / TILES)];
      stirring.add(tileKey(tx, tz));
      claimFor(tx, tz);
      for (const [dx, dz] of [[1, 0], [-1, 0], [0, 1], [0, -1]] as const) {
        const [mx, mz] = [n % TILES + dx, Math.floor(n / TILES) + dz];
        if (mx < 0 || mz < 0 || mx >= TILES || mz >= TILES) continue;
        stirring.add(tileKey(tx + dx, tz + dz));
        if (windowed(WINDOWED + 2, mz * TILES + mx)) claimFor(tx + dx, tz + dz);
      }
    }
    for (let n = 0; n < TILES * TILES; n++) {
      const [tx, tz] = [corner[0] + (n % TILES), corner[1] + Math.floor(n / TILES)];
      const key = tileKey(tx, tz);
      if (stirring.has(key)) {
        calm.set(key, 0);
        continue;
      }
      if (terrain.claimedOf(tx, tz) < 0) continue;
      const calmed = (calm.get(key) ?? 0) + 1;
      calm.set(key, calmed);
      if (calmed === 1) writes.add(key);
      if (calmed >= SLEEPS && terrain.release(tx, tz)) {
        stats.released++;
        calm.delete(key);
      }
    }
    for (let n = 0; n < AROUND * AROUND; n++) {
      const [rx, rz] = [corner[0] + (n % AROUND) - 1, corner[1] + Math.floor(n / AROUND) - 1];
      if ((act[AWAKE * 2 + (n >>> 5)]! >>> (n & 31)) & 1) wake(rx, rz);
    }
  };

  /** Gives the tile at `bx, bz` in the window a slot of its own water, written at this frame's store. */
  const claimFor = (bx: number, bz: number) => {
    if (!inWindow(bx, bz)) return;
    const had = terrain.claimedOf(bx, bz);
    if (terrain.claim(bx, bz) < 0) stats.refused++;
    else {
      if (had < 0) stats.claimed++;
      writes.add(tileKey(bx, bz));
    }
  };

  return {
    cells,
    columnAt,
    /** Where a world column of the window sends its water, in cells a second towards +x, -x, +z and -z. */
    outAt: (column: d.v2i) => {
      'use gpu';
      if (!within(column - cornerOf())) return d.vec4f();
      return d.vec4f(held.$[slotOf(column)].waterOut);
    },
    warmthAt,
    /** The window's corner, in world columns. */
    cornerOf,
    /** The water's surface over the window into the waterline the sea reads, behind the land. */
    water: passes.drawing({
      label: 'water',
      Vertex: Wave,
      at: waveAt,
      cutout: (wave: d.Infer<typeof Wave>) => {
        'use gpu';
        return wave.position.z <= std.textureLoad(beds.$.depth, d.vec2i(wave.position.xy), 0);
      },
      pixelOf: lineOf,
      color: waterline,
      primitive: { cullMode: 'none' },
      draw: (pass) => pass.draw(6 * VOLUME * VOLUME),
    }),
    /** The water's surface in depth alone, for TAA to follow it and for what flies over it. */
    waterDepth: passes.drawing({
      label: 'water depth',
      Vertex: Wave,
      at: waveAt,
      primitive: { cullMode: 'none' },
      draw: (pass) => pass.draw(6 * VOLUME * VOLUME),
    }),
    /** The lava over the window, drawn with the land. */
    lava: passes.drawing({
      label: 'lava',
      Vertex: Flow,
      at: flowAt,
      pixelOf: lavaPixel,
      color: passes.shaded,
      primitive: { cullMode: 'none' },
      draw: (pass) => pass.draw(6 * VOLUME * VOLUME),
    }),
    /** Whether a world column lies in the window, where the columns, not the sea's plane, hold the water. */
    inside: (column: d.v2i) => {
      'use gpu';
      return within(column - cornerOf());
    },

    /**
     * Pours water and lava, in cells a second, on each column within `reach` of a point for
     * `seconds` of the steps. With `hot`, lava wells only from hot rock, a volcano's. Lava pours
     * only in the window. Returns whether it runs: past 16 running at once, a pour is refused. A
     * pour held back for 30 seconds of steps by a tile past the window that is never stepped is
     * dropped, and calls `dropped`.
     */
    pour(x: number, z: number, options: { seconds: number; reach?: number; water?: number; lava?: number; hot?: boolean; dropped?: () => unknown }) {
      if (running.length >= POURS) return false;
      const { seconds, reach = 0.5, water = 0, lava = 0, hot = false, dropped } = options;
      const pour: Running = { at: [Math.floor(x), Math.floor(z)], reach, water, lava, hot, left: seconds, held: 0, dropped };
      running.push(pour);
      // Whoever steps a column pours on it: the window's tiles take slots, the tiles past it wake
      sourcedTiles(pour, (bx, bz) => {
        claimFor(bx, bz);
        wake(bx, bz);
      });
      return true;
    },

    /** Wakes the tile at `bx, bz` past the window: its water runs from the next frame on, until it is quiet for a second. */
    wake,

    /** The awake tiles stepping, each one's tile, slot and awake index. */
    awakeSlots: () => farTiles.flatMap((tile, index) => (tile.slot === SHUT ? [] : [[tile.tile.x, tile.tile.y, tile.slot, index] as const])),

    /** Each awake tile's flows, as the window's columns keep theirs, 16 × 16 a tile by its awake index. */
    farFlows,

    /**
     * The tiles given their own water so far and those refused it with the pools full; those woken,
     * put to sleep and whose slots went back; those awake and stepping now, and waiting.
     */
    get pooled() {
      return { ...stats, waiting: queue.size };
    },

    /**
     * The largest pools of molten lava in the window as last read back, the largest first: the
     * middle of each tile of `TILE` columns' lava and how many columns of it hold lava, each
     * counted by its heat.
     */
    pools(count: number) {
      if (!read) return [];
      const origin = terrain.origins[0]!;
      const [cornerX, cornerZ] = [origin.x + MARGIN, origin.y + MARGIN];
      const side = VOLUME / TILE;
      const tiles = Array.from({ length: side * side }, () => ({ x: 0, z: 0, columns: 0 }));
      for (let z = 0; z < VOLUME; z++) {
        for (let x = 0; x < VOLUME; x++) {
          const slot = (((cornerZ + z) % VOLUME) + VOLUME) % VOLUME * VOLUME + ((((cornerX + x) % VOLUME) + VOLUME) % VOLUME);
          const glow = read[slot * 4 + 1]! > WET ? read[slot * 4 + 2]! : 0;
          if (glow <= 0) continue;
          const tile = tiles[Math.floor(z / TILE) * side + Math.floor(x / TILE)]!;
          tile.x += (cornerX + x + 0.5) * glow;
          tile.z += (cornerZ + z + 0.5) * glow;
          tile.columns += glow;
        }
      }
      return tiles
        .filter(({ columns }) => columns > 0)
        .sort((a, b) => b.columns - a.columns)
        .slice(0, count)
        .map(({ x, z, columns }) => ({ x: x / columns, z: z / columns, columns }));
    },

    /**
     * The columns of the window whose water churns hardest as last read back, where falls land,
     * the hardest first, at most `SPRAYING`: each column's middle and its churn.
     */
    churning: () => churned,

    /**
     * The water and lava over a world column as last read back, in cells deep, and the lava's
     * heat, or undefined outside the window and before the first read. About the probed column it
     * also gives the ground they lie on, the top of the stretch under them, not a roof over them.
     */
    depthsAt(x: number, z: number) {
      const origin = terrain.origins[0]!;
      const [cx, cz] = [Math.floor(x), Math.floor(z)];
      const [lx, lz] = [cx - origin.x - MARGIN, cz - origin.y - MARGIN];
      if (near) {
        const [px, pz] = [cx - near[0]!, cz - near[1]!];
        const at = 4 + (pz * PROBED + px) * 4;
        if (px >= 0 && pz >= 0 && px < PROBED && pz < PROBED && near[at]! >= 0) {
          return { water: near[at]!, lava: near[at + 1]!, melt: near[at + 2]!, ground: near[at + 3] };
        }
      }
      if (!read || lx < 0 || lz < 0 || lx >= VOLUME || lz >= VOLUME) return undefined;
      const slot = (((cz % VOLUME) + VOLUME) % VOLUME) * VOLUME + (((cx % VOLUME) + VOLUME) % VOLUME);
      return { water: read[slot * 4]!, lava: read[slot * 4 + 1]!, melt: read[slot * 4 + 2]! };
    },

    /**
     * Runs the steps due for the frame's time, after the terrain records, hands `told` the cells
     * of glass and rock and the burned columns the GPU told of since the last read, and reads back
     * the columns about `x`, `z`, where the player stands.
     */
    record(frame: Frame, told: (kind: number, x: number, y: number, z: number) => void, x: number, z: number) {
      const bytes = eventReader.take();
      if (bytes) {
        const written = bytes[0]!;
        for (let n = Math.max(seen, written - RING); n < written; n++) {
          const at = 4 + (n % RING) * 4;
          told(bytes[at + 3]!, bytes[at]!, bytes[at + 1]!, bytes[at + 2]!);
        }
        seen = written;
      }
      const taken = depthReader.take();
      if (taken) {
        read = taken;
        churned = churnedIn(taken);
      }
      near = probeReader.take() ?? near;
      probeAt.write(d.vec2i(Math.floor(x), Math.floor(z)));

      const steps = sim.advance(frame.dt);
      // A tile a pour reaches stays awake past the window, which may have left it since it began
      if (steps > 0) for (const pour of running) sourcedTiles(pour, wake);
      frames++;
      // Tiles bedded in this frame's upload come awake, with the window's flows or still ones
      for (const [index, key] of terrain.bedded) {
        if (awakeKeys[index] !== key || ready[index]) continue;
        ready[index] = 1;
        quiet[index] = 0;
        generations[index]!++;
        farTiles[index]!.fresh = handed[index] ? HANDED : FRESH;
        farChanged = true;
      }
      // A tile whose bed was refused, the pools full, sleeps again, so that no face holds for it
      for (const index of awakeOf.values()) if (!ready[index] && !terrain.bedding(index)) sleep(index);
      // As the window moves, the tiles leaving give their water and flows to their slots and wake,
      // and those coming in take theirs, and an awake tile's flows; bed work for a tile the window
      // takes is cancelled with its entry
      const origin = terrain.origins[0]!;
      const now: [number, number] = [(origin.x + MARGIN) / SIDE, (origin.y + MARGIN) / SIDE];
      const moved = !corner || corner[0] !== now[0] || corner[1] !== now[1];
      if (moved) {
        const from = corner ?? now;
        const was = corner;
        corner = now;
        for (let n = 0; n < TILES * TILES; n++) {
          const [tx, tz] = [n % TILES, Math.floor(n / TILES)];
          const [lx, lz] = [from[0] + tx, from[1] + tz];
          const leaves = lx < now[0] || lz < now[1] || lx >= now[0] + TILES || lz >= now[1] + TILES;
          let out = was && leaves ? terrain.claimedOf(lx, lz) : -1;
          // A tile leaving at rest goes back to the generator's water, and nothing wakes
          if (out >= 0 && (calm.get(tileKey(lx, lz)) ?? 0) >= 1 && terrain.release(lx, lz)) {
            stats.released++;
            out = -1;
          }
          if (leaves) calm.delete(tileKey(lx, lz));
          tileSlots[n] = out >= 0 ? out : SHUT;
          tileLeaving[n] = SHUT;
          if (out >= 0) {
            terrain.watered(lx, lz);
            const index = wake(lx, lz);
            if (index >= 0) {
              handed[index] = 1;
              tileLeaving[n] = index;
            }
          }
          const into = terrain.poolOf(now[0] + tx, now[1] + tz);
          tileSlots[TILES * TILES + n] = into >= 0 ? into : SHUT;
          const woke = awakeOf.get(tileKey(now[0] + tx, now[1] + tz));
          tileAwake[n] = woke !== undefined && ready[woke] ? woke : SHUT;
          if (woke !== undefined) sleep(woke);
        }
        const quads = (words: Uint32Array, count: number) =>
          Array.from({ length: count / 4 }, (_, n) => d.vec4u(...(words.subarray(n * 4, n * 4 + 4) as unknown as [number, number, number, number])));
        tiled.write({
          before: d.vec2i(...from),
          after: d.vec2i(...now),
          slots: quads(tileSlots, 2 * TILES * TILES),
          awake: quads(tileAwake, TILES * TILES),
          leaving: quads(tileLeaving, TILES * TILES),
        });
        moves++;
        seaFrames = SEA_FRAMES;
      }
      // An edit wakes its tiles past the window and the eight about each, or lays an awake one's bed
      // and rims again
      if (terrain.edited.length) farChanged = true;
      for (const key of terrain.edited) {
        const [bx, bz] = placeOf(key);
        for (let dz = -1; dz <= 1; dz++) {
          for (let dx = -1; dx <= 1; dx++) {
            const index = awakeOf.get(tileKey(bx + dx, bz + dz));
            if (index !== undefined && ready[index]) {
              terrain.bed(bx + dx, bz + dz, index);
              quiet[index] = 0;
            }
            wake(bx + dx, bz + dz);
          }
        }
      }
      const act = activityReader.take();
      if (act && copied) {
        keepAwake(act, copied);
        copied = undefined;
      }
      serve();
      if (farChanged || moved) {
        high = 0;
        farTiles.forEach((tile, index) => {
          if (!ready[index]) {
            tile.slot = SHUT;
            return;
          }
          high = index + 1;
          const [bx, bz] = placeOf(awakeKeys[index]!);
          tile.tile = d.vec2i(bx, bz);
          tile.slot = terrain.poolOf(bx, bz);
        });
        farTiles.forEach((tile, index) => {
          if (!ready[index]) return;
          const [bx, bz] = placeOf(awakeKeys[index]!);
          const sides = [pastOf(bx + 1, bz), pastOf(bx - 1, bz), pastOf(bx, bz + 1), pastOf(bx, bz - 1)];
          tile.sides = d.vec4u(...(sides.map(([code]) => code) as [number, number, number, number]));
          tile.slots = d.vec4u(...(sides.map(([, slot]) => slot) as [number, number, number, number]));
          const around = [[bx + 1, bz], [bx - 1, bz], [bx, bz + 1], [bx, bz - 1]] as const;
          tile.edited = around.reduce((bits, [x, z], side) => bits | (terrain.touched(x, z) ? 1 << side : 0), terrain.touched(bx, bz) ? EDITED : 0);
        });
        far.write({ tiles: farTiles });
        for (let n = 0; n < AROUND * AROUND; n++) {
          const [bx, bz] = [now[0] + (n % AROUND) - 1, now[1] + Math.floor(n / AROUND) - 1];
          const [past, slot] = inWindow(bx, bz) ? [ASLEEP, SHUT] : pastOf(bx, bz);
          ringCodes[n] = d.vec4u(past, slot, terrain.touched(bx, bz) ? 1 : 0, 0);
        }
        const edited = [0, 0];
        for (let n = 0; n < TILES * TILES; n++) if (terrain.touched(now[0] + (n % TILES), now[1] + Math.floor(n / TILES))) edited[n >>> 5]! |= 1 << (n & 31);
        ringed.write({ codes: ringCodes, edited: d.vec2u(edited[0]! >>> 0, edited[1]! >>> 0) });
        stats.awake = awakeOf.size;
        stats.stepping = ready.reduce((sum, on) => sum + on, 0);
        farChanged = false;
      }
      // A pour runs, and its clock with it, only while every column its water reaches is stepped: a
      // tile past the window waiting for an entry or a slot holds it back, so it owes nothing
      if (steps > 0) {
        const pouring = running.filter((pour) => {
          let stepped = true;
          sourcedTiles(pour, (bx, bz) => {
            const index = awakeOf.get(tileKey(bx, bz));
            if (!inWindow(bx, bz) && (index === undefined || !ready[index] || farTiles[index]!.slot === SHUT)) stepped = false;
          });
          pour.held = stepped ? 0 : pour.held + steps * STEP;
          return stepped && (pour.left -= steps * STEP) >= 0;
        });
        for (let n = running.length - 1; n >= 0; n--) {
          const pour = running[n]!;
          if (pour.left >= 0 && pour.held < WAITS) continue;
          running.splice(n, 1);
          if (pour.left >= 0) pour.dropped?.();
        }
        pours.write({
          count: pouring.length,
          items: Array.from({ length: POURS }, (_, n) => {
            const pour = pouring[n];
            return {
              at: d.vec2i(...(pour?.at ?? [0, 0])),
              reach: pour?.reach ?? 0,
              water: pour?.water ?? 0,
              lava: pour?.lava ?? 0,
              hot: pour?.hot ? 1 : 0,
            };
          }),
        });
      }
      // Tiles whose water moved, and those given a slot, write all of it there for the levels to lay
      let writing = 0;
      for (const key of writes) {
        const [tx, tz] = placeOf(key);
        const slot = terrain.claimedOf(tx, tz);
        if (slot < 0 || !inWindow(tx, tz)) continue;
        stored[writing++] = d.vec4i(tx, tz, slot, 0);
        terrain.watered(tx, tz);
      }
      writes.clear();
      if (writing > 0) storing.write({ count: writing, tiles: stored });
      const priming = farTiles.some((tile) => tile.fresh !== 0);
      const packing = !copied && frame.time - packetAt >= PACKET;
      const pass = frame.encoder.beginComputePass();
      if (moved) admit.with(pass).dispatchWorkgroups(VOLUME / 8, VOLUME / 8);
      if (seaFrames > 0) {
        seaRing.with(pass).dispatchWorkgroups(AROUND * AROUND);
        seaFrames--;
      }
      if (priming && high > 0) prime.with(pass).dispatchWorkgroups(high);
      // The far tiles step beside the window's, each reading the other's flows across their faces
      for (let n = 0; n < steps; n++) {
        flow.with(pass).dispatchWorkgroups(VOLUME / 8, VOLUME / 8);
        if (high > 0) farFlow.with(pass).dispatchWorkgroups(high);
        move.with(pass).dispatchWorkgroups(VOLUME / 8, VOLUME / 8);
        if (high > 0) farMove.with(pass).dispatchWorkgroups(high);
      }
      // A tile just woken is primed once
      if (priming) {
        for (const tile of farTiles) tile.fresh = 0;
        farChanged = true;
      }
      if (writing > 0) store.with(pass).dispatchWorkgroups(writing);
      if (packing) differ.with(pass).dispatchWorkgroups(TILES * TILES);
      probe.with(pass).dispatchWorkgroups(1);
      pass.end();
      // A packet copies the activity out and clears it, with the next read waiting for the last
      if (packing) {
        const raw = root.unwrap(frame.encoder);
        raw.copyBufferToBuffer(root.unwrap(activities), 0, root.unwrap(packets), 0, ACTIVITY * 4);
        raw.clearBuffer(root.unwrap(activities));
        copied = { ...filling, frame: frames };
        filling = { generations: generations.slice(), moves, frame: frames };
        packetAt = frame.time;
        activityReader.request();
      }
      eventReader.capture(frame);
      depthReader.capture(frame);
      activityReader.capture(frame);
      probeReader.request();
      probeReader.capture(frame);
    },

    initAsync: () => Promise.all([admit, flow, move, store, differ, probe, prime, seaRing, farFlow, farMove].map((kernel) => kernel.initAsync())),

    destroy() {
      for (const made of [cells, events, pours, depths, keeps, probes, middles, warmth, farFlows, activities, packets, ringSeas, eventReader, depthReader, probeReader, activityReader]) made.destroy();
    },
  };
}

export type Fluid = ReturnType<typeof create>;
