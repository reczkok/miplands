import { type Frame, readback } from '@typegpu/kit';
import { d, std, tgpu, type TgpuMutable, type TgpuRoot } from 'typegpu';
import { SIDE, SIDE_SHIFT, SIDES } from '../world/bricks.ts';
import { VOLUME } from '../world/cells.ts';

export const State = { none: 0, closed: 1, open: 2, beyond: 4, waiting: 8, cold: 16 } as const;
export const SLOTS = 16;
const SEEDS = 5;
const START = 3;
const SETTLED = START + 5 * SEEDS;
const WORDS = SETTLED + SLOTS;
const STEP = 64;
const UNSEEN = 0xffffffff;

export interface Ground {
  readonly side: number;
  readonly tiles: number;
  readonly corner: () => d.v2i;
  readonly window: () => d.v2i;
  // A solid column has floor -1
  readonly floor: (column: d.v2i, y: number) => number;
  readonly missing: (column: d.v2i) => boolean;
  // Components are floor, water depth and interval. Interval -2 means backing is pending
  readonly near: (column: d.v2i, y: number) => d.v3f;
  // Tile x, z and residency (0 absent, 1 ready, 2 pending)
  readonly tile: (index: number) => d.v3i;
  readonly far: (index: number, column: d.v2i, y: number) => d.v3f;
  readonly cold: (column: d.v2i, y: number) => d.v3f;
  readonly nearOutlet: (column: d.v2i, level: number) => boolean;
  readonly farOutlet: (index: number, column: d.v2i, level: number) => boolean;
  revision(): string;
  origin(): readonly [number, number];
}

export type Aim = { readonly x: number; readonly z: number; readonly level: number; readonly ticket: number };
export type Running = { readonly corner: readonly [number, number]; readonly level: number; readonly slot: number };

const Plan = d.struct({ at: d.vec2i, level: d.i32, ticket: d.u32, force: d.u32 });
const Sample = d.struct({ corner: d.vec2i, level: d.i32, used: d.u32 });
const Root = d.struct({ flags: d.atomic(d.u32), lowest: d.atomic(d.u32), count: d.atomic(d.u32) });
const Draw = d.struct({ vertexCount: d.u32, instanceCount: d.atomic(d.u32), firstVertex: d.u32, firstInstance: d.u32 });
const Dispatch = d.struct({ x: d.u32, y: d.u32, z: d.u32 });

export function create(root: TgpuRoot, ground: Ground, faces: TgpuMutable<d.WgslArray<d.Vec4f>>, tone: number) {
  const S = ground.side;
  const N = S * S;
  const GROUPS = Math.ceil(N / STEP);
  const jumps = Math.ceil(Math.log2(N - 1));

  const plan = root.createUniform(Plan);
  const running = root.createUniform(d.arrayOf(Sample, SLOTS));
  const sampleTicket = root.createUniform(d.u32);
  const keeping = root.createUniform(d.arrayOf(d.vec4u, Math.ceil(SEEDS / 4)));
  const kept = new Uint32Array(4 * Math.ceil(SEEDS / 4));

  const f = root.createBuffer(d.arrayOf(d.i32, N)).$usage('storage');
  const o = root.createBuffer(d.arrayOf(d.i32, N)).$usage('storage');
  const parents = root.createBuffer(d.arrayOf(d.atomic(d.u32), N)).$usage('storage');
  const labels = [
    root.createBuffer(d.arrayOf(d.u32, N)).$usage('storage'),
    root.createBuffer(d.arrayOf(d.u32, N)).$usage('storage'),
  ] as const;
  const summary = root.createBuffer(d.arrayOf(Root, N)).$usage('storage');
  const masks = root.createBuffer(d.arrayOf(d.i32, SLOTS * N)).$usage('storage');
  const reply = root.createBuffer(d.arrayOf(d.atomic(d.u32), WORDS + SEEDS)).$usage('storage');
  const dispatch = root.createBuffer(Dispatch).$usage('storage', 'indirect');
  const draws = root.createBuffer(Draw, (buffer) => buffer.patch({ vertexCount: 6 })).$usage('storage', 'indirect');
  const result = readback.create(root, reply, { bytes: true, size: WORDS * 4, decode: (bytes) => new Uint32Array(bytes.slice(0)) });

  const finals = labels[jumps % 2]!.as('readonly');
  const floor = f.as('mutable');
  const owner = o.as('mutable');
  const parent = parents.as('mutable');
  const stats = summary.as('mutable');
  const saved = masks.as('mutable');
  const packet = reply.as('mutable');
  const groups = dispatch.as('mutable');
  const draw = draws.as('mutable');

  const localOf = (i: number) => {
    'use gpu';
    return d.vec2i(i % S, std.intdiv(i, S));
  };
  const indexOf = (local: d.v2i) => {
    'use gpu';
    if (std.any(std.lt(local, d.vec2i())) || std.any(std.ge(local, d.vec2i(S)))) return d.u32(UNSEEN);
    return d.u32(local.y * S + local.x);
  };

  const mark = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [STEP], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= N) return;
      const at = ground.corner() + localOf(id.x);
      floor.$[id.x] = d.i32(ground.floor(at, plan.$.level - 1));
      owner.$[id.x] = 0;
      std.atomicStore(parent.$[id.x], id.x);
      std.atomicStore(stats.$[id.x].flags, 0);
      std.atomicStore(stats.$[id.x].lowest, UNSEEN);
      std.atomicStore(stats.$[id.x].count, 0);
    }),
  });
  const nearOwners = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= VOLUME || id.y >= VOLUME) return;
      const at = ground.window() + d.vec2i(id.xy);
      const i = indexOf(at - ground.corner());
      if (i === UNSEEN || floor.$[i] < 0) return;
      const water = ground.near(at, d.f32(plan.$.level) - 0.5);
      owner.$[i] = std.select(d.i32(-1), 1, water.z >= 0);
      if (water.z === 0 && ground.nearOutlet(at, plan.$.level)) owner.$[i] = -2;
      if (water.z >= 0) floor.$[i] = d.i32(water.x);
    }),
  });
  const farOwners = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [SIDE * SIDE], in: { id: d.builtin.workgroupId, lane: d.builtin.localInvocationIndex } })(
      ({ id, lane }) => {
        'use gpu';
        if (id.x >= ground.tiles) return;
        const tile = ground.tile(id.x);
        if (tile.z === 0) return;
        const at = tile.xy * SIDE + d.vec2i(lane % SIDE, std.intdiv(lane, SIDE));
        const i = indexOf(at - ground.corner());
        if (i === UNSEEN || floor.$[i] < 0) return;
        const water = ground.far(id.x, at, d.f32(plan.$.level) - 0.5);
        owner.$[i] = std.select(-1, d.i32(id.x) + 2, water.z >= 0);
        if (water.z === 0 && ground.farOutlet(id.x, at, plan.$.level)) owner.$[i] = -2;
        if (water.z >= 0) floor.$[i] = d.i32(water.x);
      },
    ),
  });

  const link = (a: number, b: number) => {
    'use gpu';
    let hi = d.u32(std.max(a, b));
    let lo = d.u32(std.min(a, b));
    while (lo < hi) {
      const p = std.atomicMin(parent.$[hi], lo);
      if (p === hi) break;
      // Reconnect the displaced link to the new parent
      hi = std.max(p, lo);
      lo = std.min(p, lo);
    }
  };
  const connect = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [STEP], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= N || floor.$[id.x] < 0) return;
      if ((id.x % S) + 1 < S && floor.$[id.x + 1] >= 0) link(id.x, id.x + 1);
      if (id.x + S < N && floor.$[id.x + S] >= 0) link(id.x, id.x + S);
    }),
  });

  const first = labels[0].as('mutable');
  const freeze = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [STEP], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= N) return;
      first.$[id.x] = std.atomicLoad(parent.$[id.x]);
    }),
  });
  const jump = labels.map((src, i) => {
    const old = src.as('readonly');
    const next = labels[1 - i]!.as('mutable');
    return root.createComputePipeline({
      compute: tgpu.computeFn({ workgroupSize: [STEP], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
        'use gpu';
        if (id.x >= N) return;
        next.$[id.x] = old.$[old.$[id.x]];
      }),
    });
  });

  const tally = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [STEP], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= N || floor.$[id.x] < 0) return;
      const local = localOf(id.x);
      const there = owner.$[id.x];
      let flag = d.u32(0);
      if (there === 0) flag = State.cold;
      if (there === -1) flag = State.waiting;
      if (there === -2) flag = State.open;
      for (let s = d.u32(0); s < 4; s++) {
        const side = local + SIDES.$[s];
        if (indexOf(side) !== UNSEEN) continue;
        flag |= std.select(d.u32(State.beyond), State.open, ground.missing(ground.corner() + side));
      }

      const label = finals.$[id.x];
      if (flag !== 0) std.atomicOr(stats.$[label].flags, flag);
      std.atomicAdd(stats.$[label].count, 1);
      // Pack height first so equal floors break ties in row-major order
      std.atomicMin(stats.$[label].lowest, d.u32(floor.$[id.x]) * N + id.x);
    }),
  });

  const belongs = (local: d.v2i, label: number) => {
    'use gpu';
    const i = indexOf(local);
    if (i === UNSEEN) return false;
    return floor.$[i] >= 0 && finals.$[i] === label;
  };
  const choose = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [1], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x !== 0) return;
      const at = plan.$.at - ground.corner();
      const next = d.arrayOf(d.u32, SEEDS)();
      for (let k = d.u32(0); k < SEEDS; k++) next[k] = UNSEEN;
      let used = d.u32(0);
      let flags = d.u32(State.none);
      for (let k = d.u32(0); k < SEEDS; k++) {
        let local = d.vec2i(at);
        if (k > 0) local += SIDES.$[k - 1];
        const i = indexOf(local);
        if (i === UNSEEN) {
          flags |= std.select(d.u32(State.beyond), State.open, ground.missing(ground.corner() + local));
          continue;
        }

        if (floor.$[i] < 0) continue;
        const label = finals.$[i];
        const flagsOfRoot = std.atomicLoad(stats.$[label].flags);
        flags |= flagsOfRoot;
        if (flagsOfRoot !== 0) continue;
        let repeated = false;
        for (let j = d.u32(0); j < used; j++) if (next[j] === label) repeated = true;
        if (repeated) continue;

        next[used] = label;
        const low = std.atomicLoad(stats.$[label].lowest);
        const lowFloor = std.intdiv(low, N);
        const source = std.select(localOf(low % N), local, d.u32(floor.$[i]) === lowFloor);
        const world = ground.corner() + source;
        let reach2 = d.u32(1);
        // Use half-cell units for the radius, capped at three cells
        for (let r = d.i32(3); r <= 7; r += 2) {
          const candidate = std.min(r, 6);
          let fits = true;
          for (let z = -3; z <= 3; z++)
            for (let x = -3; x <= 3; x++) {
              if (4 * (x * x + z * z) <= candidate * candidate && !belongs(source + d.vec2i(x, z), label)) fits = false;
            }
          if (!fits) break;
          reach2 = d.u32(candidate);
        }

        let replaces = d.u32(0);
        for (let s = d.u32(0); s < SLOTS; s++) {
          if (running.$[s].used === 0) continue;
          const before = indexOf(world - running.$[s].corner);
          if (before !== UNSEEN && saved.$[s * N + before] >= 0) replaces |= d.u32(1) << s;
        }

        const out = START + 5 * used;
        std.atomicStore(packet.$[out], std.atomicLoad(stats.$[label].count));
        std.atomicStore(packet.$[out + 1], d.u32(world.x));
        std.atomicStore(packet.$[out + 2], d.u32(world.y));
        std.atomicStore(packet.$[out + 3], lowFloor);
        std.atomicStore(packet.$[out + 4], reach2 | (replaces << 8));
        used++;
      }

      let dirty = plan.$.force !== 0;
      let unchanged = d.u32(0);
      for (let k = d.u32(0); k < SEEDS; k++) {
        const previous = std.atomicLoad(packet.$[WORDS + k]);
        if (previous !== UNSEEN) {
          let same = false;
          for (let j = d.u32(0); j < used; j++) same = same || previous === next[j];
          if (same) unchanged++;
          else dirty = true;
        }
        std.atomicStore(packet.$[WORDS + k], next[k]);
        if (k >= used) std.atomicStore(packet.$[START + 5 * k], 0);
      }
      dirty = dirty || unchanged !== used;
      if (dirty) std.atomicStore(draw.$.instanceCount, 0);
      groups.$ = Dispatch({ x: std.select(d.u32(0), GROUPS, dirty && used !== 0), y: 1, z: 1 });
      std.atomicStore(packet.$[0], plan.$.ticket);
      std.atomicStore(packet.$[1], std.select(flags, State.closed, used > 0));
    }),
  });

  const sheet = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [STEP], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= N || floor.$[id.x] < 0) return;
      const label = finals.$[id.x];
      let picked = false;
      for (let k = d.u32(0); k < SEEDS; k++) picked = picked || std.atomicLoad(packet.$[WORDS + k]) === label;
      if (!picked) return;
      const local = localOf(id.x);
      const at = ground.corner() + local;
      let edges = d.u32(0);
      // Top-face edge bits use z first, then x
      if (!belongs(local + d.vec2i(0, -1), label)) edges |= 1;
      if (!belongs(local + d.vec2i(0, 1), label)) edges |= 2;
      if (!belongs(local + d.vec2i(-1, 0), label)) edges |= 4;
      if (!belongs(local + d.vec2i(1, 0), label)) edges |= 8;
      const slot = std.atomicAdd(draw.$.instanceCount, 2);
      const level = d.f32(plan.$.level);
      faces.$[slot] = d.vec4f(at.x, level - 1, at.y, d.u32(2 | (tone << 3)) | (edges << 6));
      faces.$[slot + 1] = d.vec4f(at.x, level, at.y, d.u32(3 | (tone << 3)) | ((((edges & 3) << 2) | (edges >>> 2)) << 6));
    }),
  });

  const keep = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [STEP], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= N || id.z >= SEEDS) return;
      const slot = keeping.$[id.z >>> 2][id.z & 3];
      if (slot >= SLOTS) return;
      const isIn = floor.$[id.x] >= 0 && finals.$[id.x] === std.atomicLoad(packet.$[WORDS + id.z]);
      saved.$[slot * N + id.x] = std.select(-1, floor.$[id.x], isIn);
    }),
  });

  const farIndex = root.createBuffer(d.arrayOf(d.u32, N)).$usage('storage');
  const indexed = farIndex.as('mutable');
  const locateFar = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [SIDE * SIDE], in: { id: d.builtin.workgroupId, lane: d.builtin.localInvocationIndex } })(
      ({ id, lane }) => {
        'use gpu';
        if (id.x >= ground.tiles) return;
        const tile = ground.tile(id.x);
        if (tile.z !== 1) return;
        const column = tile.xy * SIDE + d.vec2i(lane % SIDE, std.intdiv(lane, SIDE));
        const i = indexOf(column - ground.corner());
        if (i !== UNSEEN) indexed.$[i] = id.x + 1;
      },
    ),
  });
  const clearSample = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [SLOTS], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= SLOTS) return;
      if (id.x === 0) std.atomicStore(packet.$[2], sampleTicket.$);
      std.atomicStore(packet.$[SETTLED + id.x], 0);
    }),
  });

  const farAt = (at: d.v2i, y: number) => {
    'use gpu';
    const index = indexOf(at - ground.corner());
    if (index !== UNSEEN) {
      const awake = indexed.$[index];
      if (awake === 0) return ground.cold(at, y);
      return ground.far(awake - 1, at, y);
    }
    const target = std.bitShiftRight(at, d.vec2u(SIDE_SHIFT));
    for (let t = d.u32(0); t < ground.tiles; t++) {
      const tile = ground.tile(t);
      if (tile.z === 1 && std.all(std.eq(tile.xy, target))) return ground.far(t, at, y);
    }
    return d.vec3f(0, 0, -2);
  };
  const sample = [ground.near, farAt].map((read, side) =>
    root.createComputePipeline({
      compute: tgpu.computeFn({ workgroupSize: [STEP], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
        'use gpu';
        if (id.x >= N || id.z >= SLOTS || running.$[id.z].used === 0) return;
        const before = saved.$[id.z * N + id.x];
        if (before < 0) return;
        const at = running.$[id.z].corner + localOf(id.x);
        const near = at - ground.window();
        const inside = std.all(std.ge(near, d.vec2i())) && std.all(std.lt(near, d.vec2i(VOLUME)));
        if (inside !== (side === 0)) return;
        const water = read(at, d.f32(before) + 0.5);
        let difference = d.u32(UNSEEN);
        if (water.z >= 0 && d.i32(water.x) === before)
          difference = std.bitcastF32toU32(std.abs(d.f32(before - running.$[id.z].level) + water.y));
        std.atomicMax(packet.$[SETTLED + id.z], difference);
      }),
    }),
  );

  const all = [mark, nearOwners, farOwners, connect, freeze, ...jump, tally, choose, sheet, keep, locateFar, clearSample, ...sample];
  return {
    draws,
    read: () => result.take(),
    initAsync: () => Promise.all(all.map((pass) => pass.initAsync())),
    record(
      frame: Frame,
      aim: Aim | undefined,
      cold: boolean,
      active: readonly Running[],
      retained: readonly number[] | undefined,
      settle: number,
      repaint = false,
    ) {
      if (!aim && !retained && settle === 0) return;
      if (aim) plan.write({ at: [aim.x, aim.z], level: aim.level, ticket: aim.ticket, force: Number(cold || repaint) });
      if (retained) {
        for (let i = 0; i < kept.length; i++) kept[i] = retained[i] ?? SLOTS;
        keeping.write(kept);
      }
      if (aim || settle !== 0) {
        const slots = Array.from({ length: SLOTS }, () => ({ corner: [0, 0] as readonly [number, number], level: 0, used: 0 }));
        for (const fill of active) slots[fill.slot] = { corner: fill.corner, level: fill.level, used: 1 };
        running.write(slots);
      }
      if (settle) {
        farIndex.clear(frame.encoder);
        sampleTicket.write(settle);
      }

      const pass = frame.encoder.beginComputePass({ label: 'fill basin' });
      if (retained) keep.with(pass).dispatchWorkgroups(GROUPS, 1, retained.length);
      if (aim) {
        if (cold) {
          mark.with(pass).dispatchWorkgroups(GROUPS);
          nearOwners.with(pass).dispatchWorkgroups(VOLUME / 8, VOLUME / 8);
          if (ground.tiles) farOwners.with(pass).dispatchWorkgroups(ground.tiles);
          connect.with(pass).dispatchWorkgroups(GROUPS);
          freeze.with(pass).dispatchWorkgroups(GROUPS);
          for (let i = 0; i < jumps; i++) jump[i % 2]!.with(pass).dispatchWorkgroups(GROUPS);
          tally.with(pass).dispatchWorkgroups(GROUPS);
        }

        choose.with(pass).dispatchWorkgroups(1);
        sheet.with(pass).dispatchWorkgroupsIndirect(dispatch);
      }

      if (settle) {
        clearSample.with(pass).dispatchWorkgroups(1);
        if (ground.tiles) locateFar.with(pass).dispatchWorkgroups(ground.tiles);
        const count = Math.max(...active.map(({ slot }) => slot)) + 1;
        for (const pipeline of sample) pipeline.with(pass).dispatchWorkgroups(GROUPS, 1, count);
      }

      pass.end();
      if (aim || settle) result.request();
      result.capture(frame);
    },
    capture(frame: Frame) {
      result.capture(frame);
    },
    destroy() {
      result.destroy();
      for (const buffer of [f, o, parents, ...labels, summary, masks, reply, dispatch, draws, farIndex]) buffer.destroy();
      for (const uniform of [plan, running, sampleTicket, keeping]) uniform.buffer.destroy();
    },
  };
}

export function answerOf(packet: Uint32Array) {
  const components: { count: number; x: number; z: number; ground: number; reach: number; replaces: number }[] = [];
  for (let i = 0; i < SEEDS; i++) {
    const at = START + 5 * i;
    const count = packet[at]!;
    if (!count) break;
    const packed = packet[at + 4]!;
    components.push({
      count,
      x: packet[at + 1]! | 0,
      z: packet[at + 2]! | 0,
      ground: packet[at + 3]!,
      reach: (packed & 0xff) / 2,
      replaces: packed >>> 8,
    });
  }
  return { ticket: packet[0]!, state: packet[1]!, components, count: components.reduce((total, component) => total + component.count, 0) };
}

export function settledOf(packet: Uint32Array) {
  return { ticket: packet[2]!, max: new Float32Array(packet.buffer, packet.byteOffset + 4 * SETTLED, SLOTS) };
}
