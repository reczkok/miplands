import { readback, type Frame } from '@typegpu/kit';
import { d, std, tgpu, type TgpuCommandEncoder, type TgpuComputePass, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { columnAt } from './columns.ts';
import { BASE_Y, CUBE, DIMS, Field, heldAt, LAYERS, N, NEAR_LEVEL, SNAP, STRAY } from './field.ts';
import { Placed } from './listed.ts';

/** The words of four columns' bytes across the field. */
const WORDS = N / 4;
/**
 * How near the eye a cube stops being drawn, and how near every cube draws, its far side too, so
 * from inside a heap its walls show round the eye, in cells.
 */
const NEAR_CUT = 1;
const CAVE = 160;
/** How deep in a cloud the eye is looked for, in cells: as deep as the veil of being inside one thickens. */
export const VEIL_DEEP = 48;
const REACH = Math.ceil(VEIL_DEEP / CUBE);
const AROUND = 2 * REACH + 1;

/**
 * The window of cubes round the eye: each column's layers as bits, the light's volume they fill,
 * and the cubes facing the air within reach of the eye, listed for the drawing.
 */
export function create(root: TgpuRoot, field: TgpuUniform<typeof Field>, most: number) {
  /** Each column's layers as bits, a texel column each. */
  const columns = root.createBuffer(d.arrayOf(d.u32, N * N)).$usage('storage');
  /** The light's volume as bytes, four columns a word, laid out as the volume's texture is, to copy there. */
  const staged = root.createBuffer(d.arrayOf(d.u32, (N * N * LAYERS) / 4)).$usage('storage');
  const volume = root.createTexture({ size: [N, LAYERS, N], dimension: '3d', format: 'r8unorm' }).$usage('sampled');
  const volumeView = volume.createView(d.texture3d(d.f32));
  /** Repeats across the window as it wraps, and clamps up and down. */
  const wrapped = root.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'repeat', addressModeV: 'clamp-to-edge', addressModeW: 'repeat' });
  /** The cubes facing the air: their texel, packed; how many there are, and the same for the drawing to read. */
  const list = root.createBuffer(d.arrayOf(d.u32, most)).$usage('storage');
  const counted = root.createBuffer(d.atomic(d.u32)).$usage('storage');
  /**
   * How many cubes the drawing reads; how far the eye is from the nearest cube, and how deep inside
   * the cloud it is, in cells. One buffer, as a vertex stage binds few storage buffers.
   */
  const listed = root.createBuffer(d.struct({ count: d.u32, closest: d.f32, deep: d.f32 })).$usage('storage');

  const columnsOut = columns.as('mutable');
  const columnsIn = columns.as('readonly');
  const stagedOut = staged.as('mutable');
  const listOut = list.as('mutable');
  const listIn = list.as('readonly');
  const countedOut = counted.as('mutable');
  const listedIn = listed.as('readonly');
  const nearestOut = listed.as('mutable');

  /** Grows the columns the window has newly taken in, four to a thread, and stages their layers for the light's volume. */
  const grow = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= WORDS || id.y >= N) return;
      const at = field.$;
      const first = d.i32(id.x * 4);
      const row = d.i32(id.y);
      const x = heldAt(first, at.low.x);
      const z = heldAt(row, at.low.y);
      if (at.all === 0 && x === heldAt(first, at.was.x) && z === heldAt(row, at.was.y)) return;
      const base = id.y * N + id.x * 4;
      const a = columnAt(d.vec2f(d.f32(x), d.f32(z)));
      const b = columnAt(d.vec2f(d.f32(x + 1), d.f32(z)));
      const c = columnAt(d.vec2f(d.f32(x + 2), d.f32(z)));
      const e = columnAt(d.vec2f(d.f32(x + 3), d.f32(z)));
      columnsOut.$[base] = a;
      columnsOut.$[base + 1] = b;
      columnsOut.$[base + 2] = c;
      columnsOut.$[base + 3] = e;
      for (let y = d.u32(0); y < LAYERS; y++) {
        const word = ((a >>> y) & 1) | (((b >>> y) & 1) << 8) | (((c >>> y) & 1) << 16) | (((e >>> y) & 1) << 24);
        stagedOut.$[(id.y * LAYERS + y) * WORDS + id.x] = word * 255;
      }
    }),
  });

  /** Lists the cubes facing the air within reach of the eye, a column a thread. */
  const gather = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= N || id.y >= N) return;
      const mask = columnsIn.$[id.y * N + id.x];
      if (mask === 0) return;
      const left = columnsIn.$[id.y * N + ((id.x + N - 1) & (N - 1))];
      const right = columnsIn.$[id.y * N + ((id.x + 1) & (N - 1))];
      const back = columnsIn.$[((id.y + N - 1) & (N - 1)) * N + id.x];
      const front = columnsIn.$[((id.y + 1) & (N - 1)) * N + id.x];
      const shut = left & right & back & front & (mask << 1) & (mask >>> 1);
      const open = mask & ~shut;
      if (open === 0) return;
      const at = field.$;
      const middle = (d.vec2f(d.f32(heldAt(d.i32(id.x), at.low.x)), d.f32(heldAt(d.i32(id.y), at.low.y))) + 0.5) * CUBE;
      if (std.distance(middle, at.eye.xz) > NEAR_LEVEL + CUBE + (STRAY + SNAP) * CUBE) return;
      let slot = std.atomicAdd(countedOut.$, std.countOneBits(open));
      for (let y = d.u32(0); y < LAYERS; y++) {
        if (((open >>> y) & 1) === 0) continue;
        // Which of its faces open onto the air: towards -x, +x, -z, +z, below and above
        const faces =
          (((left >>> y) & 1) ^ 1) |
          ((((right >>> y) & 1) ^ 1) << 1) |
          ((((back >>> y) & 1) ^ 1) << 2) |
          ((((front >>> y) & 1) ^ 1) << 3) |
          ((((mask << 1) >>> y) & 1 ^ 1) << 4) |
          ((((mask >>> 1) >>> y) & 1 ^ 1) << 5);
        if (slot < most) listOut.$[slot] = id.x | (y << 9) | (id.y << 13) | (faces << 22);
        slot += 1;
      }
    }),
  });

  /** The field's density at a point in its own cells, from 0 in clear air to 1 deep in a cube: its cubes' texels blended only near their faces, as a finer volume's blur would. */
  const densityAt = (at: d.v3f) => {
    'use gpu';
    const texel = d.vec3f(at.x, at.y - BASE_Y, at.z) / CUBE - 0.5;
    const whole = std.floor(texel);
    const blend = std.smoothstep(d.vec3f(0.125), d.vec3f(0.875), texel - whole);
    return std.textureSampleLevel(volumeView.$, wrapped.$, (whole + 0.5 + blend) / DIMS, 0).x;
  };

  const nearest = tgpu.workgroupVar(d.atomic(d.u32));
  const clearest = tgpu.workgroupVar(d.atomic(d.u32));
  /**
   * One of a workgroup's lanes, each looking a column round the eye over, that together find how
   * far the eye is from the nearest cube round it, and, in a cube, how far from the nearest clear one.
   */
  const findEye = (lane: number) => {
    'use gpu';
    if (lane === 0) {
      std.atomicStore(nearest.$, std.bitcastF32toU32(d.f32(1e9)));
      std.atomicStore(clearest.$, std.bitcastF32toU32(d.f32(VEIL_DEEP)));
    }
    std.workgroupBarrier();
    const eye = field.$.eye;
    const local = d.vec3f(eye.x, eye.y - BASE_Y, eye.z) / CUBE;
    const middle = d.vec2i(std.floor(local.xz));
    if (lane < AROUND * AROUND) {
      const dz = d.i32(std.floor(d.f32(lane) / AROUND));
      const x = middle.x + d.i32(lane) - dz * AROUND - REACH;
      const z = middle.y + dz - REACH;
      const mask = columnsIn.$[d.u32(z & (N - 1)) * N + d.u32(x & (N - 1))];
      let closest = d.f32(1e9);
      let clear = d.f32(VEIL_DEEP);
      for (let y = d.u32(0); y < LAYERS; y++) {
        // The distance from the eye to this cube, 0 inside it
        const corner = d.vec3f(d.f32(x), d.f32(y), d.f32(z));
        const off = std.length(std.clamp(local, corner, corner + 1) - local) * CUBE;
        if (((mask >>> y) & 1) === 1) closest = std.min(closest, off);
        else clear = std.min(clear, off);
      }
      // Distances are never negative, so their bits order as they do
      std.atomicMin(nearest.$, std.bitcastF32toU32(closest));
      std.atomicMin(clearest.$, std.bitcastF32toU32(clear));
    }
    std.workgroupBarrier();
    if (lane === 0) {
      const own = d.i32(std.floor(local.y));
      const ownMask = columnsIn.$[d.u32(middle.y & (N - 1)) * N + d.u32(middle.x & (N - 1))];
      const inside = own >= 0 && own < LAYERS && ((ownMask >>> d.u32(own)) & 1) === 1;
      // Over the top layer and under the lowest lies clear air too
      const clear = std.min(std.bitcastU32toF32(std.atomicLoad(clearest.$)), std.min(LAYERS - local.y, local.y) * CUBE);
      nearestOut.$.closest = std.bitcastU32toF32(std.atomicLoad(nearest.$));
      nearestOut.$.deep = std.select(d.f32(0), clear, inside);
    }
  };

  /** Where a listed cube's middle lies in the field's own cells. */
  const middleOf = (packed: number) => {
    'use gpu';
    const at = field.$;
    const x = heldAt(d.i32(packed & (N - 1)), at.low.x);
    const z = heldAt(d.i32((packed >>> 13) & (N - 1)), at.low.y);
    const y = d.f32((packed >>> 9) & (LAYERS - 1));
    return (d.vec3f(d.f32(x), y, d.f32(z)) + 0.5) * CUBE + d.vec3f(0, BASE_Y, 0);
  };
  const place = (cell: number) => {
    'use gpu';
    return Placed({ middle: middleOf(listIn.$[cell]) + field.$.drift, size: d.vec3f(CUBE) });
  };
  /** The height of the floor of a listed cube's heap: its column's lowest layer, which `columnAt` lays on the heap's floor. */
  const floorOf = (cell: number, _where: d.Infer<typeof Placed>) => {
    'use gpu';
    const packed = listIn.$[cell];
    const mask = columnsIn.$[((packed >>> 13) & (N - 1)) * N + (packed & (N - 1))];
    return BASE_Y + d.f32(std.countTrailingZeros(mask)) * CUBE;
  };
  // Nothing about a cube discards its pixels, so each pixel shades once behind the depth test;
  // past `NEAR_LEVEL` the far levels draw its column instead
  const visible = (cell: number) => {
    'use gpu';
    if (cell >= listedIn.$.count) return false;
    const packed = listIn.$[cell];
    const toEye = field.$.eye - middleOf(packed);
    if (std.length(toEye.xz) >= NEAR_LEVEL) return false;
    const off = std.length(std.max(std.abs(toEye) - CUBE / 2, d.vec3f(0)));
    if (off <= NEAR_CUT) return false;
    if (off < CAVE) return true;
    // Only a cube with an open face turned to the eye shows
    const faces = packed >>> 22;
    const half = CUBE / 2;
    return (
      ((faces & 1) !== 0 && toEye.x < -half) ||
      ((faces & 2) !== 0 && toEye.x > half) ||
      ((faces & 4) !== 0 && toEye.z < -half) ||
      ((faces & 8) !== 0 && toEye.z > half) ||
      ((faces & 16) !== 0 && toEye.y < -half) ||
      ((faces & 32) !== 0 && toEye.y > half)
    );
  };

  const seen = readback.create(root, listed, { decode: (value: { deep: number }) => value.deep });
  const tally = readback.create(root, counted, { bytes: true, hz: 2, decode: (bytes: ArrayBuffer) => new Uint32Array(bytes)[0]! });

  return {
    columns,
    densityAt,
    wrapped,
    findEye,
    /** The listed cubes facing the air, drawn out to `NEAR_LEVEL`. */
    drawn: {
      place,
      floorOf,
      visible,
      held: {
        count: () => {
          'use gpu';
          return std.min(listedIn.$.count, most);
        },
        entry: (lane: number) => {
          'use gpu';
          return lane;
        },
      },
    },
    /** How far the eye is from the nearest cube, and how deep inside the cloud it is, in cells. */
    closest: () => {
      'use gpu';
      return listedIn.$.closest;
    },
    deep: () => {
      'use gpu';
      return listedIn.$.deep;
    },
    /** How many cubes face the air, and how deep in a cloud the eye is, as last read back. */
    get count() {
      return tally.latest ?? 0;
    },
    get inside() {
      return seen.latest ?? 0;
    },

    /** Grows the columns the window scrolled in. */
    grow(pass: TgpuComputePass) {
      grow.with(pass).dispatchWorkgroups(Math.ceil(WORDS / 8), N / 8);
    },
    /** Fills the light's volume from what grew, and empties the list for the gather. */
    grown(encoder: TgpuCommandEncoder) {
      const raw = root.unwrap(encoder);
      raw.copyBufferToTexture({ buffer: root.unwrap(staged), bytesPerRow: N, rowsPerImage: LAYERS }, { texture: root.unwrap(volume) }, [N, LAYERS, N]);
      raw.clearBuffer(root.unwrap(counted));
    },
    gather(pass: TgpuComputePass) {
      gather.with(pass).dispatchWorkgroups(N / 8, N / 8);
    },
    /** Hands the gather's count to the drawing, and reads it back. */
    gathered(frame: Frame) {
      root.unwrap(frame.encoder).copyBufferToBuffer(root.unwrap(counted), 0, root.unwrap(listed), 0, 4);
      tally.request();
      tally.capture(frame);
    },
    /** Reads back how deep in a cloud the eye is, once the bakes found it. */
    found(frame: Frame) {
      seen.request();
      seen.capture(frame);
    },

    initAsync: () => Promise.all([grow.initAsync(), gather.initAsync()]).then(() => undefined),

    destroy() {
      for (const made of [columns, staged, volume, list, counted, listed, seen, tally]) made.destroy();
    },
  };
}
