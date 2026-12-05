import { readback, type Frame } from '@typegpu/kit';
import { d, std, tgpu } from 'typegpu';
import { VOLUME } from '../../world/cells.ts';
import { SKY } from '../pools.ts';
import { FILM } from '../edges.ts';
import { countOf, Depths, DEPTHS_HEADER, firstOf, WET } from './schema.ts';
import type { Spaces } from './spaces.ts';
import type { State } from './state.ts';

/** The side of the square of columns about the player read back every frame, in columns. */
const PROBED = 8;
/** The side of the square of columns whose spaces at the player's height are read back. */
const BODY_PROBED = 3;
/**
 * The probe's rows: its corner, then each column's water, ground and drift, -1 water outside the
 * window; then the intervals at and above the player's height and their two drifts, three rows
 * per column of the smaller square.
 */
const BODY_OFFSET = 1 + PROBED * PROBED;
const PROBE_ROWS = BODY_OFFSET + BODY_PROBED * BODY_PROBED * 3;
/** The words of the depths' header: the window's corner, then whether its last listing failed to fit. */
const HEADER = DEPTHS_HEADER * 2;
/** Water churned this hard throws up spray, from this many columns at most. */
const SPRAY_HALF = std.pack2x16float(d.vec2f(0, 0.5)) >>> 16;
const SPRAYING = 48;

type Churned = { x: number; z: number; churn: number; surface: number };

/** The water about the player read back every frame, and the window's depths read back ten times a second. */
export function create(state: State, spaces: Spaces) {
  const { root, records, cell, depth, depths, cornerOf, slotOf, within } = state;
  const { window, windowFlows } = spaces;
  const probeAt = root.createUniform(d.struct({ column: d.vec2i, height: d.f32 }));
  const probes = root.createBuffer(d.arrayOf(d.vec4f, PROBE_ROWS)).$usage('storage');
  const probed = probes.as('mutable');

  /** How fast water leaves a space along x and z, including the sides that become falls. */
  const currentOf = (slot: number, k: number) => {
    'use gpu';
    if (k < 0) return d.vec2f();
    if (k === 0) {
      const here = cell.$.columns[slot];
      return (here.kept.xz - here.kept.yw) / std.max(here.water, FILM);
    }
    const space = cell.$.spaces[firstOf(cell.$.columns[slot].shelves) + d.u32(k) - 1];
    return (space.kept.xz - space.kept.yw) / std.max(space.water, FILM);
  };
  const probeInterval = (slot: number, ground: number, k: number) => {
    'use gpu';
    if (k < 0) return d.vec4f();
    const gap = window.gap(slot, ground, d.u32(k), true);
    return d.vec4f(gap.x, gap.y, std.min(gap.z, gap.y), d.f32(k));
  };
  const probe = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [PROBED, PROBED], in: { id: d.builtin.localInvocationId } })(({ id }) => {
      'use gpu';
      const corner = probeAt.$.column - d.i32(PROBED / 2);
      if (id.x === 0 && id.y === 0) {
        probed.$[0] = d.vec4f(d.vec2f(corner), 0, 0);
        // The records' heap gives back what it refused this frame before the CPU reads it
        records.store.settle();
      }
      const column = corner + d.vec2i(id.xy);
      const at = 1 + id.y * PROBED + id.x;
      if (within(column - cornerOf())) {
        const sample = depth.$[slotOf(column)];
        probed.$[at] = d.vec4f(std.bitcastU32toF32(sample.x), std.unpack2x16float(sample.y).x, currentOf(slotOf(column), 0));
      } else probed.$[at] = d.vec4f(-1, 0, 0, 0);

      if (id.x >= BODY_PROBED || id.y >= BODY_PROBED) return;
      const body = probeAt.$.column + d.vec2i(id.xy) - d.i32((BODY_PROBED - 1) / 2);
      const sample = d.u32(BODY_OFFSET) + (id.y * BODY_PROBED + id.x) * 3;
      if (!within(body - cornerOf())) {
        probed.$[sample] = d.vec4f();
        probed.$[sample + 1] = d.vec4f();
        probed.$[sample + 2] = d.vec4f();
        return;
      }
      const slot = slotOf(body);
      const ground = cell.$.columns[slot].seen;
      const y = probeAt.$.height;
      const here = windowFlows.intervalAt(slot, ground, y);
      let above = d.i32(-1);
      let lowest = d.f32(SKY);
      const count = countOf(cell.$.columns[slot].shelves);
      for (let k = d.u32(0); k <= count; k++) {
        const gap = window.gap(slot, ground, k, false);
        if (gap.x > y && gap.x < lowest && gap.x < gap.y) {
          lowest = gap.x;
          above = d.i32(k);
        }
      }
      probed.$[sample] = probeInterval(slot, ground, here);
      probed.$[sample + 1] = probeInterval(slot, ground, above);
      probed.$[sample + 2] = d.vec4f(currentOf(slot, here), currentOf(slot, above));
    }),
  });

  /** The last depths and probe the CPU adopted, each kept safe from late copies with the newest unread one. */
  let near: Float32Array | undefined;
  const depthCopies = Array.from({ length: 3 }, () => {
    const bytes = new ArrayBuffer(d.sizeOf(Depths));
    return { words: new Uint32Array(bytes), values: new Float32Array(bytes) };
  });
  let read: (typeof depthCopies)[number] | undefined;
  const probeCopies = Array.from({ length: 3 }, () => new Float32Array(PROBE_ROWS * 4));
  const depthReader = readback.create(root, depths, {
    bytes: true,
    hz: 10,
    decode(bytes): (typeof depthCopies)[number] {
      const latest = depthReader.latest;
      const copy = depthCopies.find((copy) => copy !== read && copy !== latest)!;
      copy.words.set(new Uint32Array(bytes));
      return copy;
    },
  });
  const probeReader = readback.create(root, probes, {
    bytes: true,
    decode(bytes): Float32Array {
      const latest = probeReader.latest;
      const copy = probeCopies.find((probe) => probe !== near && probe !== latest)!;
      copy.set(new Float32Array(bytes));
      return copy;
    },
  });
  let churned: Churned[] = [];
  /** How many times the window's depths have been read back. */
  let readings = 0;
  const probePoint = { column: d.vec2i(), height: 0 };

  /** The word of a probed column's row, where the probe covers it in the window. */
  function probeSlot(cx: number, cz: number) {
    if (!near) return undefined;
    const px = cx - near[0]!;
    const pz = cz - near[1]!;
    const at = 4 + (pz * PROBED + px) * 4;
    return px >= 0 && pz >= 0 && px < PROBED && pz < PROBED && near[at]! >= 0 ? at : undefined;
  }
  function bodySlot(cx: number, cz: number) {
    if (!near || probeSlot(cx, cz) === undefined) return undefined;
    const inset = (PROBED - BODY_PROBED + 1) / 2;
    const x = cx - near[0]! - inset;
    const z = cz - near[1]! - inset;
    if (x < 0 || z < 0 || x >= BODY_PROBED || z >= BODY_PROBED) return undefined;
    return (BODY_OFFSET + (z * BODY_PROBED + x) * 3) * 4;
  }
  function bodyInterval(at: number, y: number) {
    const probe = near!;
    if (probe[at]! <= y && y < probe[at + 1]!) return at;
    if (probe[at + 4]! <= y && y < probe[at + 5]!) return at + 4;
    return undefined;
  }
  /** The words of a world column's depths, where the last read captured it. */
  function depthSlot(cx: number, cz: number) {
    if (!read) return undefined;
    const lx = cx - (read.words[HEADER]! | 0);
    const lz = cz - (read.words[HEADER + 1]! | 0);
    if (lx < 0 || lz < 0 || lx >= VOLUME || lz >= VOLUME) return undefined;
    return ((((cz % VOLUME) + VOLUME) % VOLUME) * VOLUME + (((cx % VOLUME) + VOLUME) % VOLUME)) * 2;
  }
  /** The water over a world column and the ground it lies on as last read back, or undefined outside the captured footprint. */
  function depthsAt(x: number, z: number) {
    const cx = Math.floor(x);
    const cz = Math.floor(z);
    const probe = probeSlot(cx, cz);
    if (probe !== undefined) return { water: near![probe]!, ground: near![probe + 1]! };
    const at = depthSlot(cx, cz);
    if (at === undefined) return undefined;
    return { water: read!.values[at]!, ground: std.unpack2x16float(read!.words[at + 1]!).x };
  }
  /** The columns churned enough to spray in a read of the depths, the hardest first. */
  const churnedIn = ({ words, values }: (typeof depthCopies)[number]) => {
    const [cornerX, cornerZ] = [words[HEADER]! | 0, words[HEADER + 1]! | 0];
    const found: Churned[] = [];
    for (let slot = 0; slot < VOLUME * VOLUME; slot++) {
      const packed = words[slot * 2 + 1]!;
      const half = packed >>> 16;
      // Positive f16 encodings sort by value. Decode only the columns that can spray.
      if (half < SPRAY_HALF || half >= 0x8000 || values[slot * 2]! < WET) continue;
      const { x: ground, y: churn } = std.unpack2x16float(packed);
      // A slot holds the column of the window that wraps to it
      const x = cornerX + (((((slot % VOLUME) - cornerX) % VOLUME) + VOLUME) % VOLUME);
      const z = cornerZ + ((((Math.floor(slot / VOLUME) - cornerZ) % VOLUME) + VOLUME) % VOLUME);
      found.push({ x: x + 0.5, z: z + 0.5, churn, surface: ground + values[slot * 2]! });
    }
    return found.sort((a, b) => b.churn - a.churn).slice(0, SPRAYING);
  };

  return {
    probe,
    /** Adopts the newest reads, and aims the next probe at the player's column and height. */
    take(x: number, y: number, z: number) {
      const taken = depthReader.take();
      if (taken) {
        read = taken;
        churned = churnedIn(taken);
        readings++;
      }
      near = probeReader.take() ?? near;
      probePoint.column.x = Math.floor(x);
      probePoint.column.y = Math.floor(z);
      probePoint.height = y;
      probeAt.write(probePoint);
    },
    capture(frame: Frame) {
      depthReader.capture(frame);
      probeReader.request();
      probeReader.capture(frame);
    },
    /**
     * Whether the last listing of the window's spaces fit, as last read back: while it does not,
     * every column keeps the spaces it had, and the land should take no more changes.
     */
    get roomy() {
      return !read || read.words[HEADER + 2] === 0;
    },
    /**
     * The columns of the window whose water churns hardest as last read back, where falls land,
     * the hardest first, at most `SPRAYING`: each column's middle and its churn.
     */
    churning: () => churned,
    /** How many times the window's depths have been read back, which `waterAt` answers from. */
    readings: () => readings,
    depthsAt,
    /** Water depth as last read back, optionally on a specific floor. */
    waterAt(x: number, z: number, floor?: number) {
      const cx = Math.floor(x);
      const cz = Math.floor(z);
      if (floor !== undefined) {
        const body = bodySlot(cx, cz);
        if (body !== undefined) {
          const interval = bodyInterval(body, floor + 0.5);
          if (interval !== undefined && near![interval] === floor) return near![interval + 2]! - floor;
        }
        const depth = depthsAt(x, z);
        return depth?.ground === floor ? depth.water : undefined;
      }
      const probe = probeSlot(cx, cz);
      if (probe !== undefined) return near![probe];
      const at = depthSlot(cx, cz);
      return at === undefined ? undefined : read!.values[at];
    },
    /** Surface of the water containing a point, null for dry and undefined where unknown. */
    surfaceAtPoint(x: number, y: number, z: number) {
      const body = bodySlot(Math.floor(x), Math.floor(z));
      if (body !== undefined) {
        const at = bodyInterval(body, y);
        if (at === undefined) return null;
        const floor = near![at]!;
        const top = near![at + 2]!;
        return top - floor > WET && y < top ? top : null;
      }
      const depths = depthsAt(x, z);
      if (!depths) return undefined;
      const top = depths.ground + depths.water;
      return depths.water > WET && depths.ground <= y && y < top ? top : null;
    },
    /** Drift of the ground interval of a probed column, in cells a second along x and z. */
    driftAt(x: number, z: number): [number, number] | undefined {
      const probe = probeSlot(Math.floor(x), Math.floor(z));
      if (probe === undefined) return undefined;
      return [near![probe + 2]!, near![probe + 3]!];
    },
    /** Drift of the probed interval holding a point, in cells a second along x and z. */
    currentAt(x: number, y: number, z: number) {
      const body = bodySlot(Math.floor(x), Math.floor(z));
      if (body === undefined) return undefined;
      const at = bodyInterval(body, y);
      if (at === undefined) return undefined;
      const drift = body + 8 + (at === body ? 0 : 2);
      return { x: near![drift]!, z: near![drift + 1]!, ground: near![at + 3] === 0 };
    },
    destroy() {
      for (const made of [probes, depthReader, probeReader]) made.destroy();
    },
  };
}
