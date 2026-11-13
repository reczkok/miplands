import { cameras, clock, materials, passes, readback, shading, type Frame } from '@typegpu/kit';
import { perlin2d, randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { DRAFT } from './blocks.ts';
import { SEA, VOLUME } from './cells.ts';
import { volcanoNear } from './land.ts';
import { MARGIN, type Terrain } from './terrain.ts';

/** The sea's surface, which columns under it start full to and the window's edge holds. */
export const LEVEL = SEA - DRAFT;
/** The sim's step, how hard a difference of surfaces drives a flow, and how much of a flow lasts a step. */
export const STEP = 1 / 60;
const PULL = 30;
const KEEPS = 0.985;
/** Lava flows this much slower, keeps less of its flow, and holds a slope this steep at rest. */
const THICK = 0.2;
const LAVA_KEEPS = 0.92;
const YIELD = 0.15;
/** Depths under this hold no water or lava to draw, meet or burn; water this thin dries away this fast. */
export const WET = 0.02;
const DRIES = 0.05;
/** A crater's vent, this near its volcano's centre, keeps its lava this deep, welling this fast in cells a second. */
const VENT = { reach: 0.02, depth: 2.5, rate: 2 };
/** The share of a volcano's radius from its centre that is hot rock, where a blast lets lava out. */
const HOT = 0.6;
/** Lava set to rock where it meets water, in cells a second, and water boiled off for each cell of it. */
const QUENCH = 1.5;
const BOILS = 0.6;
/** The share of lava's glow that spreads to each column further from it. */
const SPREADS = 0.82;
/** Lava this deep burns what grows where it lies. */
const BURNS = 0.1;

/** What the GPU tells the CPU of: a cell of rock set where lava met water, a column lava burned. */
export const Event = { rock: 0, burn: 1 } as const;
const RING = 1024;
/** The side of the tiles lava's pools are counted in, in columns. */
const TILE = 16;
/** Pours running at once. */
const POURS = 16;

const VENTED = 1;
const HEATED = 2;
const BURNT = 4;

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
  /** The glow of lava around the column, and how fast its water moves. */
  heat: d.f32,
  speed: d.f32,
  /** The glow the column takes on at the next step, spread from its neighbours'. */
  glow: d.f32,
});
const Events = d.struct({ written: d.atomic(d.u32), items: d.arrayOf(d.vec4i, RING) });
/** Water or lava poured on the columns within `reach` of a column, in cells a second each; lava only on hot rock when `hot`. */
const Pour = d.struct({ at: d.vec2i, reach: d.f32, water: d.f32, lava: d.f32, hot: d.u32 });
const Pours = d.struct({ count: d.u32, items: d.arrayOf(Pour, POURS) });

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
const Wave = d.struct({
  position: d.vec4f,
  near: d.vec3f,
  normal: d.vec3f,
  /** How deep the water is, how fast it runs and the share of the columns around that hold it. */
  deep: d.f32,
  speed: d.f32,
  share: d.f32,
});
/** A corner of the lava's surface, from the eye. */
const Flow = d.struct({ position: d.vec4f, world: d.vec3f, near: d.vec3f });
const Seen = d.struct({ color: d.vec4f });
/** No water: the distance a pixel of the waterline holds where none was drawn, as bits. */
const DRY = 0x7f7fffff;
/**
 * The water's surface over the window as the sea reads it, a pixel at a time: its distance from
 * the eye along the pixel's ray, its normal's x and z, its depth, and its speed with the share of
 * the columns around it that hold water, packed into bits.
 */
export const waterline = passes.output(d.vec4u, {
  clear: d.vec4u(DRY, 0, 0, 0),
  write: (line: d.Infer<typeof Line>) => {
    'use gpu';
    return d.vec4u(line.bits);
  },
});
const Line = d.struct({ bits: d.vec4u });
const lineOf = (wave: d.Infer<typeof Wave>) => {
  'use gpu';
  const normal = std.normalize(wave.normal);
  return Line({
    bits: d.vec4u(
      std.bitcastF32toU32(std.length(wave.near)),
      std.pack2x16float(normal.xz),
      std.bitcastF32toU32(wave.deep),
      std.pack2x16float(d.vec2f(wave.speed, wave.share)),
    ),
  });
};
const Unpacked = d.struct({ distance: d.f32, normal: d.vec3f, deep: d.f32, speed: d.f32, share: d.f32 });
/** Unpacks a pixel of the waterline: its distance, normal, depth, speed and share of wet columns around. */
export const waveOf = (bits: d.v4u) => {
  'use gpu';
  const xz = std.unpack2x16float(bits.y);
  const flow = std.unpack2x16float(bits.w);
  return Unpacked({
    distance: std.bitcastU32toF32(bits.x),
    normal: d.vec3f(xz.x, std.sqrt(std.max(1 - std.dot(xz, xz), 0)), xz.y),
    deep: std.bitcastU32toF32(bits.z),
    speed: flow.x,
    share: flow.y,
  });
};
/** Lava's cooled crust, its glow where the crust breaks, and how fast the crust drifts. */
const CRUST = d.vec3f(0.02, 0.016, 0.015);
const GLOW = d.vec3f(4, 0.85, 0.07);
const DRIFT = 0.07;
/**
 * How far a point of lava's crust lies from the seam between its plate and the next: plates a
 * cell or two across about points scattered one to a square, and the distance from the nearest
 * point to the second nearest's.
 */
const seamAt = (p: d.v2f) => {
  'use gpu';
  const square = std.floor(p);
  let nearest = d.f32(9);
  let second = d.f32(9);
  for (let n = 0; n < 9; n++) {
    const cell = square + d.vec2f(d.f32(n % 3) - 1, d.f32(std.intdiv(n, 3)) - 1);
    randf.seed2(cell);
    const point = cell + d.vec2f(randf.sample(), randf.sample());
    const away = std.distance(p, point);
    second = std.min(second, std.max(nearest, away));
    nearest = std.min(nearest, away);
  }
  return second - nearest;
};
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
}

/**
 * Creates the water and lava over the volume's columns: each column holds a depth of each,
 * flowing to its four neighbours as their surfaces differ, the water freely and the lava thickly,
 * at a fixed step on the GPU. Columns under the sea start full and the window's edge holds the
 * sea's level, so the sea beyond stays a plane; volcano craters well with lava; lava that meets
 * water sets to rock, and lava burns what grows where it runs. A column keeps its slot as the
 * window moves, a slot being its world column wrapped to the window's size.
 */
export function create(root: TgpuRoot, terrain: Terrain, time: TgpuUniform<d.F32>) {
  const sim = clock.fixedStep({ step: STEP, maxSteps: 3 });
  const cells = root.createBuffer(d.arrayOf(Cell, VOLUME * VOLUME)).$usage('storage');
  const events = root.createBuffer(Events).$usage('storage');
  const pours = root.createBuffer(Pours).$usage('storage');
  /** Each column's water and lava by its slot, for the CPU to know where the player swims. */
  const depths = root.createBuffer(d.arrayOf(d.vec2f, VOLUME * VOLUME)).$usage('storage');
  const cell = cells.as('mutable');
  const held = cells.as('readonly');
  const told = events.as('mutable');
  const poured = pours.as('readonly');
  const depth = depths.as('mutable');
  const grounds = terrain.grounds.as('readonly');
  const { where } = terrain;
  /**
   * Each slot's glow and the height of its lava's top, texel for slot, for what lava lights to
   * read without binding the sim's buffers: wrapping, a texel's neighbours are its column's.
   */
  const warmth = root.createTexture({ size: [VOLUME, VOLUME], format: 'rgba16float' }).$usage('storage', 'sampled');
  const warming = warmth.createView(d.textureStorage2d('rgba16float', 'write-only'));
  const warmed = warmth.createView(d.texture2d(d.f32));
  const wrapping = root.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat' });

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
  /** The ground of a column by its place in the window. */
  const groundAt = (local: d.v2i) => {
    'use gpu';
    return d.f32(grounds.$[local.y * VOLUME + local.x]);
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

  /** Takes each slot whose column left the window for the one that came in. */
  const admit = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= VOLUME || id.y >= VOLUME) return;
      const thread = threadOf(id);
      const slot = id.y * VOLUME + id.x;
      if (std.all(std.eq(cell.$[slot].owner, thread.xy))) return;
      const ground = groundAt(thread.zw);
      const off = volcanoNear(d.vec2f(thread.xy) + 0.5);
      let flags = d.u32(0);
      if (off < HOT) flags |= HEATED;
      if (off < VENT.reach) flags |= VENTED;
      cell.$[slot] = Cell({
        owner: thread.xy,
        water: std.max(LEVEL - ground, 0),
        lava: 0,
        waterOut: d.vec4f(),
        lavaOut: d.vec4f(),
        rock: 0,
        built: 0,
        seen: ground,
        flags,
        heat: 0,
        speed: 0,
        glow: 0,
      });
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
      let falls = d.vec4f();
      let slides = d.vec4f();
      let around = d.f32(0);
      for (let side = 0; side < 4; side++) {
        const next = thread.zw + SIDES.$[side];
        if (!within(next)) continue;
        const there = Cell(cell.$[slotOf(thread.xy + SIDES.$[side])]);
        const beside = groundAt(next);
        around += there.heat;
        const fall = ground + here.lava + here.water - (beside + there.lava + there.water);
        const slide = ground + here.lava - (beside + there.lava);
        const mask = d.vec4f(d.f32(side === 0), d.f32(side === 1), d.f32(side === 2), d.f32(side === 3));
        falls += mask * fall;
        slides += mask * ((std.abs(slide) - YIELD) * std.sign(slide));
      }
      const waterOut = std.max(here.waterOut * KEEPS + falls * (STEP * PULL), d.vec4f());
      const lavaOut = std.max(here.lavaOut * LAVA_KEEPS + slides * (STEP * PULL * THICK), d.vec4f());
      // No column gives more than it holds
      cell.$[slot].waterOut = waterOut * std.min(1, here.water / std.max(std.dot(waterOut, d.vec4f(STEP)), 1e-6));
      cell.$[slot].lavaOut = lavaOut * std.min(1, here.lava / std.max(std.dot(lavaOut, d.vec4f(STEP)), 1e-6));
      // Lava glows where it lies and the glow spreads, fading a share with each column it crosses
      cell.$[slot].glow = std.mix(here.heat, std.max(std.min(here.lava, 1), around * (SPREADS / 4)), 0.2);
    }),
  });

  /** Tells the CPU of a cell of rock or a burned column. */
  const tell = (at: d.v3i, kind: number) => {
    'use gpu';
    const n = std.atomicAdd(told.$.written, 1);
    told.$.items[n % RING] = d.vec4i(at, kind);
  };

  /**
   * Moves the fluids along the flows, wells lava at vents, adds the pours, sets lava that meets
   * water to rock, burns what lava reaches and holds the sea at the window's edge.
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
      for (let side = 0; side < 4; side++) {
        if (!within(thread.zw + SIDES.$[side])) continue;
        const there = Cell(cell.$[slotOf(thread.xy + SIDES.$[side])]);
        // A neighbour's flow towards this column runs along the opposite side
        water += STEP * along(there.waterOut, side ^ 1);
        lava += STEP * along(there.lavaOut, side ^ 1);
      }
      for (let n = d.u32(0); n < poured.$.count; n++) {
        const pour = poured.$.items[n];
        const off = d.vec2f(thread.xy - pour.at);
        if (std.dot(off, off) > pour.reach * pour.reach) continue;
        water += STEP * pour.water;
        if (pour.hot === 0 || (here.flags & HEATED) !== 0) lava += STEP * pour.lava;
      }
      if ((here.flags & VENTED) !== 0) lava = std.max(lava, std.min(VENT.depth, lava + STEP * VENT.rate));
      if (water < WET) water -= STEP * DRIES;
      water = std.max(water, 0);
      lava = std.max(lava, 0);

      let flags = here.flags;
      let rock = here.rock;
      // The ground rose under the column by the rock it told of, or by a block set in it
      let built = std.max(here.built - std.max(ground - here.seen, 0), 0);
      if (lava > WET && water > WET) {
        const set = std.min(lava, STEP * QUENCH);
        lava -= set;
        rock += set;
        water = std.max(water - set * BOILS, 0);
      }
      if (rock >= 1) {
        tell(d.vec3i(thread.x, d.i32(ground + built), thread.y), Event.rock);
        rock -= 1;
        built += 1;
      }
      if (lava > BURNS && (flags & BURNT) === 0) {
        tell(d.vec3i(thread.x, d.i32(ground), thread.y), Event.burn);
        flags |= BURNT;
      }
      // The window's edge stands in the sea beyond it
      const local = thread.zw;
      if ((local.x === 0 || local.y === 0 || local.x === VOLUME - 1 || local.y === VOLUME - 1) && ground < LEVEL) {
        water = std.max(LEVEL - ground - lava, 0);
      }
      cell.$[slot].water = water;
      cell.$[slot].lava = lava;
      cell.$[slot].rock = rock;
      cell.$[slot].built = built;
      cell.$[slot].seen = ground;
      cell.$[slot].flags = flags;
      cell.$[slot].heat = here.glow;
      std.textureStore(warming.$, id.xy, d.vec4f(here.glow, ground + lava, 0, 1));
      cell.$[slot].speed = std.length(here.waterOut.xz - here.waterOut.yw) / std.max(water, 0.25);
      depth.$[slot] = d.vec2f(water, lava);
    }),
  });

  /** The ground, water, lava and speed of a world column in the window; a ground of -1 outside it. */
  const columnAt = (column: d.v2i) => {
    'use gpu';
    const local = column - cornerOf();
    if (!within(local)) return d.vec4f(-1, 0, 0, 0);
    const there = held.$[slotOf(column)];
    return d.vec4f(groundAt(local), there.water, there.lava, there.speed);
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
   * it, so water spills over a step's lip rather than dipping under it, their mean depth and
   * speed, and how many hold it.
   */
  const aroundCorner = (corner: d.v2i, lava: boolean) => {
    'use gpu';
    let top = d.f32(-1e9);
    let sums = d.vec2f();
    let wet = d.f32(0);
    for (let n = 0; n < 4; n++) {
      const there = columnAt(corner - d.vec2i(n & 1, n >> 1));
      const amount = std.select(there.y, there.z, lava);
      if (there.x >= 0 && amount > WET) {
        top = std.max(top, there.x + there.z + std.select(there.y, d.f32(0), lava));
        sums += d.vec2f(amount, there.w);
        wet += 1;
      }
    }
    return d.vec4f(top, sums / std.max(wet, 1), wet);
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
    if (corner.z === 0) return Wave({ position: NOWHERE, near: d.vec3f(), normal: d.vec3f(0, 1, 0), deep: 0, speed: 0, share: 0 });
    const here = aroundCorner(corner.xy, false);
    let heights = d.vec4f();
    for (let side = 0; side < 4; side++) {
      const there = aroundCorner(corner.xy + SIDES.$[side], false);
      heights += d.vec4f(d.f32(side === 0), d.f32(side === 1), d.f32(side === 2), d.f32(side === 3)) * std.select(here.x, there.x, there.w > 0);
    }
    const world = d.vec3f(d.f32(corner.x), here.x, d.f32(corner.y));
    const view = cameras.current.$;
    return Wave({
      position: view.viewProjection * d.vec4f(world, 1),
      near: world - view.position,
      normal: d.vec3f(heights.y - heights.x, 2, heights.w - heights.z),
      deep: here.y,
      speed: here.z,
      share: here.w / 4,
    });
  };

  /** The lava's surface: a quad over each column that holds lava. */
  const flowAt = (vertexIndex: number) => {
    'use gpu';
    const corner = quadOf(vertexIndex, true);
    if (corner.z === 0) return Flow({ position: NOWHERE, world: d.vec3f(), near: d.vec3f() });
    const world = d.vec3f(d.f32(corner.x), aroundCorner(corner.xy, true).x, d.f32(corner.y));
    const view = cameras.current.$;
    return Flow({ position: view.viewProjection * d.vec4f(world, 1), world, near: world - view.position });
  };

  /** Lava: a dark crust drifting over a glow that shows through its cracks and lights itself. */
  const lavaPixel = (flow: d.Infer<typeof Flow>) => {
    'use gpu';
    const normal = std.normalize(std.cross(std.dpdy(flow.near), std.dpdx(flow.near)));
    const drift = d.vec2f(time.$ * DRIFT, time.$ * DRIFT * 0.6);
    // Plates of crust a cell or two across, warped a little, split by bright seams that widen
    // where the flow pulls them apart
    const warp = d.vec2f(perlin2d.sample(flow.world.xz * 0.3 + drift), perlin2d.sample(flow.world.xz * 0.3 + 17.1 - drift)) * 0.6;
    const seam = seamAt(flow.world.xz * 0.6 + warp + drift);
    const widen = 0.08 + 0.12 * std.saturate(perlin2d.sample(flow.world.xz * 0.15 - drift) + 0.3);
    const cracks = 1 - std.smoothstep(0, widen, seam);
    const pulse = 0.75 + 0.25 * perlin2d.sample(flow.world.xz * 0.2 + time.$ * 0.4);
    const material = materials.matte(CRUST);
    material.roughness = 0.75;
    material.occlusion = terrain.shelterAt(flow.world + d.vec3f(0, 0.5, 0), d.f32(1));
    material.emission = GLOW * (cracks * pulse + 0.002);
    return Seen({ color: d.vec4f(shading.shade(material, shading.pointAt(flow.world, std.faceForward(normal, std.neg(normal), flow.near))), 1) });
  };

  const eventReader = readback.create(root, events, { bytes: true, hz: 20, decode: (bytes) => new Int32Array(bytes.slice(0)) });
  const depthReader = readback.create(root, depths, { bytes: true, hz: 10, decode: (bytes) => new Float32Array(bytes.slice(0)) });
  /** The events read so far, the depths last read and the pours running. */
  let seen = 0;
  let read: Float32Array | undefined;
  const running: Running[] = [];

  return {
    cells,
    columnAt,
    warmthAt,
    /** The window's corner, in world columns. */
    cornerOf,
    /** The water's surface over the window into the waterline the sea reads, behind the land. */
    water: passes.drawing({
      label: 'water',
      Vertex: Wave,
      at: waveAt,
      pixelOf: lineOf,
      color: waterline,
      depthStencil: { depthWriteEnabled: false, depthCompare: 'less' },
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
     * `seconds`. With `hot`, lava wells only from hot rock, a volcano's.
     */
    pour(x: number, z: number, options: { seconds: number; reach?: number; water?: number; lava?: number; hot?: boolean }) {
      if (running.length >= POURS) running.shift();
      const { seconds, reach = 0.5, water = 0, lava = 0, hot = false } = options;
      running.push({ at: [Math.floor(x), Math.floor(z)], reach, water, lava, hot, left: seconds });
    },

    /**
     * The largest pools of lava in the window as last read back, the largest first: the middle
     * of each tile of `TILE` columns' lava and how many columns of it hold lava.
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
          if (read[slot * 2 + 1]! <= WET) continue;
          const tile = tiles[Math.floor(z / TILE) * side + Math.floor(x / TILE)]!;
          tile.x += cornerX + x + 0.5;
          tile.z += cornerZ + z + 0.5;
          tile.columns++;
        }
      }
      return tiles
        .filter(({ columns }) => columns > 0)
        .sort((a, b) => b.columns - a.columns)
        .slice(0, count)
        .map(({ x, z, columns }) => ({ x: x / columns, z: z / columns, columns }));
    },

    /**
     * The water and lava over a world column as last read back, in cells deep, or undefined
     * outside the window and before the first read.
     */
    depthsAt(x: number, z: number) {
      const origin = terrain.origins[0]!;
      const [cx, cz] = [Math.floor(x), Math.floor(z)];
      const [lx, lz] = [cx - origin.x - MARGIN, cz - origin.y - MARGIN];
      if (!read || lx < 0 || lz < 0 || lx >= VOLUME || lz >= VOLUME) return undefined;
      const slot = (((cz % VOLUME) + VOLUME) % VOLUME) * VOLUME + (((cx % VOLUME) + VOLUME) % VOLUME);
      return { water: read[slot * 2]!, lava: read[slot * 2 + 1]! };
    },

    /**
     * Runs the steps due for the frame's time, after the terrain records, and hands `told` the
     * cells of rock and burned columns the GPU told of since the last read.
     */
    record(frame: Frame, told: (kind: number, x: number, y: number, z: number) => void) {
      const bytes = eventReader.take();
      if (bytes) {
        const written = bytes[0]!;
        for (let n = Math.max(seen, written - RING); n < written; n++) {
          const at = 4 + (n % RING) * 4;
          told(bytes[at + 3]!, bytes[at]!, bytes[at + 1]!, bytes[at + 2]!);
        }
        seen = written;
      }
      read = depthReader.take() ?? read;

      const steps = sim.advance(frame.dt);
      if (steps > 0) {
        for (let n = running.length - 1; n >= 0; n--) if ((running[n]!.left -= steps * STEP) < 0) running.splice(n, 1);
        pours.write({
          count: running.length,
          items: Array.from({ length: POURS }, (_, n) => {
            const pour = running[n];
            return {
              at: d.vec2i(...(pour?.at ?? [0, 0])),
              reach: pour?.reach ?? 0,
              water: pour?.water ?? 0,
              lava: pour?.lava ?? 0,
              hot: pour?.hot ? 1 : 0,
            };
          }),
        });
        const pass = frame.encoder.beginComputePass();
        for (let n = 0; n < steps; n++) {
          admit.with(pass).dispatchWorkgroups(VOLUME / 8, VOLUME / 8);
          flow.with(pass).dispatchWorkgroups(VOLUME / 8, VOLUME / 8);
          move.with(pass).dispatchWorkgroups(VOLUME / 8, VOLUME / 8);
        }
        pass.end();
      }
      eventReader.capture(frame);
      depthReader.capture(frame);
    },

    initAsync: () => Promise.all([admit, flow, move].map((kernel) => kernel.initAsync())),

    destroy() {
      for (const made of [cells, events, pours, depths, warmth, eventReader, depthReader]) made.destroy();
    },
  };
}

export type Fluid = ReturnType<typeof create>;
