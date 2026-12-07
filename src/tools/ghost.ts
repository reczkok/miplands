import { cameras, type Frame, frames, passes } from '@typegpu/kit';
import { d, std, tgpu, type TgpuCommandEncoder, type TgpuRoot } from 'typegpu';
import { SIDE_SHIFT } from '../world/bricks.ts';
import * as basinOf from './basin.ts';
import { BEDROCK, CEILING, Kind, STOREYS, VOLUME } from '../world/cells.ts';
import { AXES, cornerOf, sidesOf, towards } from '../render/faces.ts';
import { held, LEAVE, sheet, sphere, toneOf, WIDEST } from '../world/rules.ts';

// List the faces a sculpt stroke changes. If a column exceeds the face budget,
// draw its box and trace the cells inside it per pixel. Water strokes use sheets instead

export const SEQUENCE = 4;
export const FACES = 131072;
const RECORDS = SEQUENCE * (2 * WIDEST + 1) ** 2;
// Two bits per block, 128 blocks per column
const MASK = 8;
// A column whose faces exceed workgroup storage takes the ray-traced path
const STASH = 768;
const SQUARE = (2 * WIDEST + 1) ** 2;

export const NONE = -1 << 30;
export const Tone = { add: 1, remove: 2, water: 3, drain: 4, level: 5 } as const;
export const Tool = { none: 0, sphere: 1, water: 2 } as const;

const LOOKS = tgpu.const(d.arrayOf(d.vec4f, 6), [
  d.vec4f(0),
  d.vec4f(0.95, 0.97, 1, 0.14),
  d.vec4f(1, 0.32, 0.22, 0.22),
  d.vec4f(0.35, 0.72, 1, 0.32),
  d.vec4f(1, 0.6, 0.3, 0.25),
  d.vec4f(0.35, 0.72, 1, 0.26),
]);
// Only water sheets need a depth offset. Sculpt faces must match traced column faces
const LIFTS = tgpu.const(d.arrayOf(d.f32, 6), [0, 0, 0, 0.2, 0.02, 0]);

const STEPPED = tgpu.const(d.arrayOf(d.vec3i, 6), [
  d.vec3i(1, 0, 0),
  d.vec3i(-1, 0, 0),
  d.vec3i(0, 1, 0),
  d.vec3i(0, -1, 0),
  d.vec3i(0, 0, 1),
  d.vec3i(0, 0, -1),
]);
/** A sheet cell's neighbours, in the order of its four edge bits */
const BESIDE = tgpu.const(d.arrayOf(d.vec2i, 4), [d.vec2i(0, -1), d.vec2i(0, 1), d.vec2i(-1, 0), d.vec2i(1, 0)]);

// columns packs the lower x and z coordinates followed by the side length
export const Step = d.struct({ centre: d.vec3i, columns: d.vec3i });
export type Step = d.Infer<typeof Step>;

// low and high bound the player. reach is the radius rounded up and reach2 is its squared value rounded down
export const Plan = d.struct({
  tool: d.u32,
  inverse: d.i32,
  kind: d.i32,
  reach2: d.i32,
  low: d.vec3i,
  reach: d.i32,
  high: d.vec3i,
  count: d.u32,
  steps: d.arrayOf(Step, SEQUENCE),
});
export type Plan = d.Infer<typeof Plan>;

// The indirect draw is followed by the first rejected face offset, or NONE_CUT
const Draw = d.struct({
  vertexCount: d.u32,
  instanceCount: d.atomic(d.u32),
  firstVertex: d.u32,
  firstInstance: d.u32,
  cut: d.atomic(d.u32),
});
const NONE_CUT = 0xffffffff;
const EMPTY = { vertexCount: 6, instanceCount: 0, firstVertex: 0, firstInstance: 0, cut: NONE_CUT };
const NO_BOXES = { vertexCount: 36, instanceCount: 0, firstVertex: 6, firstInstance: 0, cut: NONE_CUT };

export interface Ground {
  readonly origin: () => d.v3i;
  readonly voxel: (local: d.v3i) => number;
  // Returns NONE outside the maps
  readonly top: (xz: d.v2i) => number;
  // Returns -1 outside the maps
  readonly surface: (xz: d.v2i) => number;
  // Floor, water depth and interval index. Index 0 is ground, -1 is solid, and -2 is outside the window
  readonly space: (xz: d.v2i, y: number) => d.v3f;
  readonly tiles: number;
  readonly basin?: basinOf.Ground;
  // Tile coordinates and a flag indicating that water data is ready
  readonly tileOf: (index: number) => d.v3i;
  readonly farSpace: (index: number, xz: d.v2i, y: number) => d.v3f;
}

// Integer fields reach the pixel flat-interpolated. record is -1 for listed faces
const Face = d.struct({ position: d.vec4f, across: d.vec2f, edges: d.vec4f, tone: d.u32, world: d.vec3f, record: d.i32 });
const Seen = d.struct({ color: d.vec4f });

export function create(root: TgpuRoot, ground: Ground, room = FACES) {
  // The fourth word of a face packs direction, tone and edge bits
  const faceCapacity = Math.max(FACES, 2 * (ground.basin?.side ?? 0) ** 2);
  const faces = root.createBuffer(d.arrayOf(d.vec4f, faceCapacity)).$usage('storage');
  const [read, written] = [faces.as('readonly'), faces.as('mutable')];
  const draws = root.createBuffer(Draw, EMPTY).$usage('storage', 'indirect');
  const counted = draws.as('mutable');
  const basin = ground.basin && basinOf.create(root, ground.basin, written, Tone.level);
  let basinShown = false;

  const records = root.createBuffer(d.arrayOf(d.vec4i, RECORDS)).$usage('storage');
  const [recorded, recordRead] = [records.as('mutable'), records.as('readonly')];
  const masks = root.createBuffer(d.arrayOf(d.u32, RECORDS * MASK)).$usage('storage');
  const [masked, maskRead] = [masks.as('mutable'), masks.as('readonly')];
  const boxes = root.createBuffer(Draw, NO_BOXES).$usage('storage', 'indirect');
  const boxed = boxes.as('mutable');

  const sheets = root.createBuffer(d.arrayOf(d.f32, SQUARE)).$usage('storage');
  const sheeted = sheets.as('mutable');
  const plan = root.createUniform(Plan);
  let walking = false;
  let planned: Plan | undefined;

  const holds = (x: number, z: number) => {
    'use gpu';
    const corner = ground.origin();
    return x >= corner.x && z >= corner.z && x < corner.x + VOLUME && z < corner.z + VOLUME;
  };
  const kindAt = (cell: d.v3i) => {
    'use gpu';
    if (cell.y < 0) return d.i32(Kind.bedrock);
    if (cell.y >= CEILING || !holds(cell.x, cell.z)) return d.i32(Kind.air);
    const corner = ground.origin();
    if (cell.y < corner.y || cell.y >= corner.y + STOREYS) {
      if (cell.y < BEDROCK) return d.i32(Kind.bedrock);
      let land = d.i32(ground.top(cell.xz));
      if (land === NONE) land = corner.y;
      if (cell.y < land) return d.i32(Kind.stone);
      return d.i32(Kind.air);
    }
    return d.i32(ground.voxel(cell - corner));
  };
  const solidAt = (cell: d.v3i) => {
    'use gpu';
    if (holds(cell.x, cell.z)) return d.i32(kindAt(cell) !== Kind.air);
    return d.i32(cell.y < d.i32(ground.top(cell.xz)));
  };

  // A workgroup spans at most two awake tiles on each axis
  const awake = tgpu.workgroupVar(d.arrayOf(d.atomic(d.i32), 4));
  // A pour outside the window wakes its tile. Until then use the terrain height as its bed
  const spaceOf = (xz: d.v2i, y: number, tile: number) => {
    'use gpu';
    const space = ground.space(xz, y);
    if (space.z > -2) return space;
    const index = std.atomicLoad(awake.$[tile]);
    if (index >= 0) {
      const far = ground.farSpace(d.u32(index), xz, y);
      if (far.z > -2) return far;
    }
    const top = ground.top(xz);
    if (top === NONE || d.f32(top) > y) return d.vec3f(0, 0, -1);
    return d.vec3f(top, 0, 0);
  };

  // Resolve water sheets separately to stay within the per-stage storage buffer limit
  const spacePass = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [8, 8],
      in: { id: d.builtin.globalInvocationId, wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex },
    })(({ id, wid, lid }) => {
      'use gpu';
      const step = plan.$.steps[0];
      const side = step.columns.z;
      const least = std.bitShiftRight(step.columns.xy + d.vec2i(wid.xy * 8), d.vec2u(SIDE_SHIFT));
      if (lid < 4) std.atomicStore(awake.$[lid], -1);
      std.workgroupBarrier();
      for (let index = lid; index < ground.tiles; index += 64) {
        const tile = ground.tileOf(index);
        const at = tile.xy - least;
        if (tile.z !== 0 && std.all(std.ge(at, d.vec2i())) && std.all(std.lt(at, d.vec2i(2))))
          std.atomicStore(awake.$[at.x + 2 * at.y], d.i32(index));
      }
      std.workgroupBarrier();
      const local = d.vec2i(id.xy);
      if (std.any(std.ge(local, d.vec2i(side)))) return;
      const cell = step.columns.xy + local;
      const centre = step.centre;
      const tile = std.bitShiftRight(cell, d.vec2u(SIDE_SHIFT)) - least;
      sheeted.$[local.x + side * local.y] = d.f32(
        sheet(
          cell.x - centre.x,
          cell.y - centre.z,
          plan.$.reach2,
          spaceOf(cell, d.f32(centre.y) + 0.5, d.u32(tile.x + 2 * tile.y)),
          plan.$.inverse,
        ),
      );
    }),
  });

  const toneAt = (cell: d.v3i) => {
    'use gpu';
    const low = plan.$.low;
    const high = plan.$.high;
    const clear = held(cell.x, cell.y, cell.z, low.x, low.y, low.z, high.x, high.y, high.z);
    let becomes = d.i32(LEAVE);
    for (let tick = d.u32(0); tick < plan.$.count; tick++) {
      const at = cell - plan.$.steps[tick].centre;
      const ball = sphere(at.x, at.y, at.z, cell.y, plan.$.reach2, plan.$.inverse, plan.$.kind, clear);
      if (ball !== LEAVE) becomes = ball;
    }
    return d.u32(toneOf(becomes, solidAt(cell)));
  };

  // Only outline boundaries between tones. Hide added faces against unchanged solid land
  const faceWith = (place: d.v3i, direction: number, tone: number) => {
    'use gpu';
    const out = STEPPED.$[direction];
    const facing = toneAt(place + out);
    if (facing === tone) return d.u32(0);
    if (tone === Tone.add && facing === 0 && solidAt(place + out) === 1) return d.u32(0);
    const axis = direction >>> 1;
    const against = direction & 1;
    const sideA = AXES.$[(axis + 1 + against) % 3];
    const sideB = AXES.$[(axis + 2 - against) % 3];
    let edges = d.u32(0);
    if (toneAt(place - sideA) !== tone || toneAt(place - sideA + out) === tone) edges |= 1;
    if (toneAt(place + sideA) !== tone || toneAt(place + sideA + out) === tone) edges |= 2;
    if (toneAt(place - sideB) !== tone || toneAt(place - sideB + out) === tone) edges |= 4;
    if (toneAt(place + sideB) !== tone || toneAt(place + sideB + out) === tone) edges |= 8;
    return direction | (tone << 3) | (edges << 6);
  };

  const faceAt = (place: d.v3i, direction: number) => {
    'use gpu';
    const tone = toneAt(place);
    if (tone === 0) return d.u32(0);
    return faceWith(place, direction, tone);
  };

  const blockOf = (k0: number, k1: number) => {
    'use gpu';
    return std.max(std.intdiv(k1 - k0 + 127, 128), 1);
  };
  // Bit 0 marks side faces in the block. Bit 1 marks top or bottom faces
  const shownIn = (record: number, at: number) => {
    'use gpu';
    return (maskRead.$[d.u32(record * MASK + (at >> 4))] >>> d.u32((at & 15) * 2)) & 3;
  };
  const recordOf = (u: number, v: number, k0: number, k1: number) => {
    'use gpu';
    const slot = std.atomicAdd(boxed.$.instanceCount, 1);
    if (slot < RECORDS) recorded.$[slot] = d.vec4i(u, v, k0, k1);
  };

  const gathered = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), MASK));
  const stash = tgpu.workgroupVar(d.arrayOf(d.vec4f, STASH));
  const found = tgpu.workgroupVar(d.atomic(d.u32));
  const listed = tgpu.workgroupVar(d.u32);
  // Keep a column in the list only if all its faces fit. Otherwise save its mask for ray tracing
  const facePass = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [128], in: { group: d.builtin.workgroupId, at: d.builtin.localInvocationIndex } })(
      ({ group, at }) => {
        'use gpu';
        if (at < MASK) std.atomicStore(gathered.$[at], 0);
        if (at === 0) std.atomicStore(found.$, 0);
        std.workgroupBarrier();
        const slot = group.x;
        const kept = slot < std.min(std.atomicLoad(boxed.$.instanceCount), RECORDS);
        if (kept) {
          // WebGPU forbids binding this buffer for both read and write through separate bindings
          const record = recorded.$[slot];
          const k0 = record.z;
          const k1 = record.w;
          const block = blockOf(k0, k1);
          let shows = d.u32(0);
          for (let k = k0 + d.i32(at) * block; k < std.min(k0 + (d.i32(at) + 1) * block, k1); k++) {
            const place = d.vec3i(record.x, k, record.y);
            const tone = toneAt(place);
            if (tone === 0) continue;
            for (let direction = d.u32(0); direction < 6; direction++) {
              const code = faceWith(place, direction, tone);
              if (code === 0) continue;
              shows |= std.select(d.u32(1), 2, direction >>> 1 === 1);
              const n = std.atomicAdd(found.$, 1);
              if (n < STASH) stash.$[n] = d.vec4f(d.vec3f(place), code);
            }
          }
          if (shows !== 0) std.atomicOr(gathered.$[at >>> 4], shows << ((at & 15) * 2));
        }
        std.workgroupBarrier();
        const many = std.atomicLoad(found.$);
        if (at === 0) {
          // Safari fails to compile a compare-exchange here. Leave rejected reservations in place
          // and clamp the draw count to the first rejection after the workgroups finish
          listed.$ = std.select(d.u32(0), FACES, many > STASH);
          if (many > 0 && many <= STASH) {
            const start = std.atomicAdd(counted.$.instanceCount, many);
            listed.$ = start;
            if (start + many > room) {
              std.atomicMin(counted.$.cut, start);
              listed.$ = FACES;
            }
          }
        }
        std.workgroupBarrier();
        if (!kept) return;
        const start = listed.$;
        if (start < FACES) {
          for (let n = at; n < many; n += 128) written.$[start + n] = d.vec4f(stash.$[n]);
          if (at === 0) recorded.$[slot].w = recorded.$[slot].z;
        } else if (at < MASK) masked.$[slot * MASK + at] = std.atomicLoad(gathered.$[at]);
      },
    ),
  });

  const settle = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      std.atomicMin(counted.$.instanceCount, std.atomicLoad(counted.$.cut));
    }),
  });

  // Overlapping stroke ticks share one column record. The first intersecting ball owns it
  const ballPass = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      const reach = plan.$.reach;
      const local = d.vec3i(id);
      const tick = local.z;
      if (tick >= d.i32(plan.$.count) || std.any(std.gt(local.xy, d.vec2i(2 * reach)))) return;
      const u = plan.$.steps[tick].centre.x - reach + local.x;
      const v = plan.$.steps[tick].centre.z - reach + local.y;
      let low = -NONE;
      let high = d.i32(NONE);
      for (let each = 0; each < d.i32(plan.$.count); each++) {
        const centre = plan.$.steps[each].centre;
        const rest = plan.$.reach2 - (u - centre.x) * (u - centre.x) - (v - centre.z) * (v - centre.z);
        if (rest < 0) {
          if (each === tick) return;
          continue;
        }
        if (each < tick) return;
        let half = d.i32(std.sqrt(d.f32(rest)));
        while ((half + 1) * (half + 1) <= rest) half++;
        while (half * half > rest) half--;
        low = std.min(low, centre.y - half);
        high = std.max(high, centre.y + half + 1);
      }
      recordOf(u, v, low, high);
    }),
  });

  const Expanded = tgpu.bindGroupLayout({
    faces: { storage: d.arrayOf(d.vec4f), access: 'mutable' },
    found: { storage: d.atomic(d.u32), access: 'mutable' },
  });
  // Expand traced columns for readback without changing the frame path
  const expandPass = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [64], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= std.min(std.atomicLoad(boxed.$.instanceCount), RECORDS)) return;
      const record = recordRead.$[id.x];
      const k0 = record.z;
      const k1 = record.w;
      const block = blockOf(k0, k1);
      for (let k = k0; k < k1; k++) {
        const shown = shownIn(d.i32(id.x), std.intdiv(k - k0, block));
        const place = d.vec3i(record.x, k, record.y);
        for (let direction = d.u32(0); direction < 6; direction++) {
          if ((shown & std.select(d.u32(1), 2, direction >>> 1 === 1)) === 0) continue;
          const code = faceAt(place, direction);
          if (code === 0) continue;
          const slot = std.atomicAdd(Expanded.$.found, 1);
          if (slot < Expanded.$.faces.length) Expanded.$.faces[slot] = d.vec4f(d.vec3f(place), code);
        }
      }
    }),
  });

  const lookOf = (across: d.v2f, width: d.v2f, edges: d.v4f, tone: number) => {
    'use gpu';
    const apart = d.vec4f(across.x / width.x, (1 - across.x) / width.x, across.y / width.y, (1 - across.y) / width.y) + (1 - edges) * 1e4;
    const near = std.min(std.min(apart.x, apart.y), std.min(apart.z, apart.w));
    const dark = 1 - std.smoothstep(1.2, 2.2, near);
    const light = 1 - std.smoothstep(2.6, 4.2, near);
    const look = LOOKS.$[tone];
    const alpha = std.max(look.w, std.max(light * 0.85, dark * 0.9));
    return d.vec4f(std.mix(look.xyz, d.vec3f(0.03), dark) * alpha, alpha);
  };
  const edgesOf = (edges: number) => {
    'use gpu';
    return d.vec4f(edges & 1, (edges >>> 1) & 1, (edges >>> 2) & 1, (edges >>> 3) & 1);
  };

  const shadeOf = (code: number, place: d.v3i, t: number, ray: d.v3f, ddx: d.v3f, ddy: d.v3f) => {
    'use gpu';
    const direction = code & 7;
    const along = sidesOf(direction);
    const normal = d.vec3f(AXES.$[direction >>> 1]);
    const sideA = d.vec3f(AXES.$[along.x]);
    const sideB = d.vec3f(AXES.$[along.y]);
    const toward = std.dot(ray, normal);
    const facing = std.select(std.min(toward, -1e-6), std.max(toward, 1e-6), toward >= 0);
    const dx = (ddx - ray * (std.dot(ddx, normal) / facing)) * t;
    const dy = (ddy - ray * (std.dot(ddy, normal) / facing)) * t;
    const off = cameras.current.$.position + ray * t - d.vec3f(place);
    const width = d.vec2f(
      std.abs(std.dot(dx, sideA)) + std.abs(std.dot(dy, sideA)),
      std.abs(std.dot(dx, sideB)) + std.abs(std.dot(dy, sideB)),
    );
    return lookOf(d.vec2f(std.dot(off, sideA), std.dot(off, sideB)), std.max(width, d.vec2f(1e-5)), edgesOf(code >>> 6), (code >>> 3) & 7);
  };

  // Trace front to back from the box entry, compositing only faces that point toward the eye
  const walked = (world: d.v3f, index: number, ddx: d.v3f, ddy: d.v3f) => {
    'use gpu';
    const record = recordRead.$[index];
    const u = record.x;
    const v = record.y;
    const k0 = record.z;
    const k1 = record.w;
    const eye = cameras.current.$.position;
    const ray = world - eye;
    const from = eye - d.vec3f(record.xzy);
    const safe = std.select(ray, d.vec3f(1e-9), std.lt(std.abs(ray), d.vec3f(1e-9)));
    const t0 = std.neg(from) / safe;
    const t1 = (d.vec3f(1, k1 - k0, 1) - from) / safe;
    const near = std.min(t0, t1);
    const far = std.max(t0, t1);
    const enter = std.max(near.x, std.max(near.y, near.z));
    const leave = std.min(far.x, std.min(far.y, far.z));
    let seen = d.vec4f();
    if (leave <= std.max(enter, 0)) return seen;
    const start = std.max(enter, 0);
    const last = k1 - k0 - 1;
    const block = blockOf(k0, k1);
    let k = std.clamp(d.i32(std.floor(from.y + ray.y * start)), 0, last);

    const ends = 2 + d.u32(ray.y > 0);
    let entry = ends;
    if (near.x >= enter) entry = d.u32(ray.x > 0);
    else if (near.z >= enter) entry = 4 + d.u32(ray.z > 0);
    else if (enter >= 0) k = std.select(last, 0, ray.y > 0);
    if (enter >= 0 && (shownIn(index, std.intdiv(k, block)) & std.select(d.u32(1), 2, entry === ends)) !== 0) {
      const code = faceAt(d.vec3i(u, k0 + k, v), entry);
      if (code !== 0) seen = shadeOf(code, d.vec3i(u, k0 + k, v), start, ray, ddx, ddy);
    }
    if (std.abs(ray.y) < 1e-9) return seen;
    const step = std.select(d.i32(-1), 1, ray.y > 0);
    for (let n = 0; n < last + 33 && seen.w < 0.99; n++) {
      const next = k + step;
      if (next < 0 || next > last) break;
      // Where the ray crosses the plane between this block and the next
      const t = (d.f32(next + d.i32(step < 0)) - from.y) / ray.y;
      if (t >= leave) break;
      const into = std.intdiv(next, block);
      if ((shownIn(index, into) & 2) === 0) {
        k = std.select(into * block, std.min(into * block + block - 1, last), step > 0);
        continue;
      }
      const code = faceAt(d.vec3i(u, k0 + next, v), ends);
      if (code !== 0) seen += shadeOf(code, d.vec3i(u, k0 + next, v), t, ray, ddx, ddy) * (1 - seen.w);
      k = next;
    }
    return seen;
  };

  const sheetAt = (cell: d.v2i) => {
    'use gpu';
    const square = plan.$.steps[0].columns;
    const at = cell - square.xy;
    if (at.x < 0 || at.y < 0 || at.x >= square.z || at.y >= square.z) return d.f32(-1);
    return sheeted.$[at.x + square.z * at.y];
  };
  const sheetPass = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      const square = plan.$.steps[0].columns;
      const local = d.vec2i(id.xy);
      if (std.any(std.ge(local, d.vec2i(square.z)))) return;
      const cell = square.xy + local;
      const height = sheetAt(cell);
      if (height < 0) return;
      let edges = d.u32(0);
      for (let n = d.u32(0); n < 4; n++) {
        const beside = sheetAt(cell + BESIDE.$[n]);
        if (beside < 0 || std.abs(beside - height) > 0.01) edges |= d.u32(1) << n;
      }
      const tone = std.select(d.u32(Tone.water), Tone.drain, plan.$.inverse === 1);
      const slot = std.atomicAdd(counted.$.instanceCount, 2);
      if (slot + 1 < FACES) {
        written.$[slot] = d.vec4f(cell.x, height - 1, cell.y, 2 | (tone << 3) | (edges << 6));
        written.$[slot + 1] = d.vec4f(cell.x, height, cell.y, 3 | (tone << 3) | ((((edges & 3) << 2) | (edges >>> 2)) << 6));
      }
    }),
  });

  return {
    plan(next: Plan | undefined) {
      if (!next && planned) {
        draws.write(EMPTY);
        boxes.write(NO_BOXES);
      }
      planned = next;
      if (next) plan.write(next);
    },

    basin,
    showBasin(show: boolean) {
      basinShown = show;
    },

    record(target: Frame | TgpuCommandEncoder) {
      if (!planned) return;
      walking = planned.tool === Tool.sphere;
      draws.write(EMPTY);
      boxes.write(NO_BOXES);
      const encoder = frames.encoderOf(target);
      const pass = encoder.beginComputePass({ label: 'brush ghost' });
      const ring = Math.ceil((2 * planned.reach + 1) / 8);
      if (planned.tool === Tool.sphere) ballPass.with(pass).dispatchWorkgroups(ring, ring, planned.count);
      else if (planned.tool === Tool.water) {
        const side = Math.ceil(planned.steps[0]!.columns.z / 8);
        spacePass.with(pass).dispatchWorkgroups(side, side);
        sheetPass.with(pass).dispatchWorkgroups(side, side);
      }
      if (walking) {
        facePass.with(pass).dispatchWorkgroups(planned.count * (2 * planned.reach + 1) ** 2);
        settle.with(pass).dispatchWorkgroups(1);
      }
      pass.end();
    },

    // GPU readback for diagnostics
    async drawn() {
      const [listed, walked] = (await Promise.all([(basinShown && basin ? basin.draws : draws).read(), boxes.read()])) as {
        instanceCount: number;
      }[];
      return { faces: listed!.instanceCount, walked: walked!.instanceCount };
    },
    async read() {
      const { faces: drawn, walked } = await this.drawn();
      if (drawn > (basinShown ? faceCapacity : FACES) || walked > RECORDS)
        throw new Error(`the ghost has ${drawn} faces and ${walked} records, past the ${FACES} and ${RECORDS} its lists hold`);
      const list = ((await faces.read()) as d.v4f[]).slice(0, drawn).map(({ x, y, z, w }) => [x, y, z, w] as const);
      if (!walking || walked === 0) return list;

      const found = root.createBuffer(d.atomic(d.u32)).$usage('storage');
      let listed = root.createBuffer(d.arrayOf(d.vec4f, 1)).$usage('storage');
      try {
        const expand = async () => {
          found.write(0);
          const encoder = root.createCommandEncoder();
          const pass = encoder.beginComputePass({ label: 'brush ghost faces' });
          expandPass
            .with(root.createBindGroup(Expanded, { faces: listed, found }))
            .with(pass)
            .dispatchWorkgroups(Math.ceil(walked / 64));
          pass.end();
          encoder.submit();
          return (await found.read()) as number;
        };
        const total = await expand();
        if (total > 1) {
          listed.destroy();
          listed = root.createBuffer(d.arrayOf(d.vec4f, total)).$usage('storage');
          await expand();
        }
        const all = ((await listed.read()) as d.v4f[]).slice(0, total);
        return [...list, ...all.map(({ x, y, z, w }) => [x, y, z, w] as const)];
      } finally {
        found.destroy();
        listed.destroy();
      }
    },

    drawing: passes.drawing({
      label: 'brush ghost',
      Vertex: Face,
      at: (vertexIndex: number, instanceIndex: number) => {
        'use gpu';
        if (vertexIndex >= 6) {
          // Wind the box inward so the far face supplies the ray endpoint
          const record = recordRead.$[std.min(instanceIndex, RECORDS - 1)];
          const vertex = vertexIndex - 6;
          const direction = std.intdiv(vertex, 6);
          const across = cornerOf(5 - (vertex % 6));
          const along = sidesOf(direction);
          const unit =
            (d.vec3f(towards(direction)) + 1) * 0.5 * d.vec3f(AXES.$[direction >>> 1]) +
            d.vec3f(AXES.$[along.x]) * across.x +
            d.vec3f(AXES.$[along.y]) * across.y;
          const least = d.vec3f(record.xzy) - 0.01;
          const world = least + unit * (d.vec3f(record.x, record.w - 1, record.y) + 1.01 - least);
          const kept = d.f32(instanceIndex < RECORDS && record.w > record.z);
          return Face({
            position: cameras.current.$.viewProjection * d.vec4f(world, 1) * kept,
            across,
            edges: d.vec4f(),
            tone: 0,
            world,
            record: d.i32(instanceIndex),
          });
        }
        const record = read.$[std.min(instanceIndex, faceCapacity - 1)];
        const code = d.u32(record.w);
        const direction = code & 7;
        const tone = (code >>> 3) & 7;
        const across = cornerOf(vertexIndex);
        const along = sidesOf(direction);
        const normal = d.vec3f(towards(direction));
        const out =
          (normal + 1) * 0.5 * d.vec3f(AXES.$[direction >>> 1]) + d.vec3f(AXES.$[along.x]) * across.x + d.vec3f(AXES.$[along.y]) * across.y;
        const world = record.xyz + out + std.select(normal, d.vec3f(0, 1, 0), tone >= Tone.water) * LIFTS.$[tone];
        const kept = d.f32(instanceIndex < faceCapacity);
        return Face({
          position: cameras.current.$.viewProjection * d.vec4f(world, 1) * kept,
          across,
          edges: edgesOf(code >>> 6),
          tone,
          world,
          record: -1,
        });
      },
      pixelOf: (face) => {
        'use gpu';
        // Take screen-space derivatives before fragment paths diverge
        const width = std.max(std.fwidth(face.across), d.vec2f(1e-5));
        const ddx = std.dpdx(face.world);
        const ddy = std.dpdy(face.world);
        if (face.record >= 0) {
          const seen = walked(face.world, face.record, ddx, ddy);
          if (seen.w <= 0) std.discard();
          return Seen({ color: seen });
        }
        return Seen({ color: lookOf(face.across, width, face.edges, face.tone) });
      },
      color: passes.shaded,
      translucent: true,
      primitive: { cullMode: 'back' },
      draw: (pass) => {
        if (basinShown && basin) pass.drawIndirect(basin.draws);
        else {
          pass.drawIndirect(draws);
          pass.drawIndirect(boxes);
        }
      },
    }),

    destroy() {
      basin?.destroy();
      for (const made of [faces, draws, records, masks, boxes, sheets]) made.destroy();
    },
  };
}
