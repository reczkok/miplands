import { cameras, passes } from '@typegpu/kit';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { AXES, cornerOf, sidesOf, towards } from './faces.ts';

/**
 * A brush's ghost: the faces of the cells a stroke would change and the sheets of water it would
 * pour, drawn over the finished picture, each face outlined dark and light where the faces beside
 * it do not go on, so it reads on bright and dark ground and through the land.
 */

/** The most faces a ghost shows; past them it shows its first. */
const FACES = 65536;

/** What a ghost face shows: cells added or taken away, water to come or to go, and a level. */
export const Tone = { add: 1, remove: 2, water: 3, drain: 4, level: 5 } as const;
/** Each tone's colour and fill's opacity, and how far its face stands off its plane. */
const TONES = tgpu.const(d.arrayOf(d.vec4f, 6), [
  d.vec4f(0),
  d.vec4f(0.95, 0.97, 1, 0.14),
  d.vec4f(1, 0.32, 0.22, 0.22),
  d.vec4f(0.35, 0.72, 1, 0.32),
  d.vec4f(1, 0.6, 0.3, 0.25),
  d.vec4f(0.35, 0.72, 1, 0.26),
]);
const LIFTS = tgpu.const(d.arrayOf(d.f32, 6), [0, 0.004, 0.004, 0.2, 0.02, 0]);

/** A step to the neighbour each way, by direction. */
const STEPS = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]] as const;

const Face = d.struct({ position: d.vec4f, across: d.vec2f, edges: d.vec4f, tone: d.f32 });
const Seen = d.struct({ color: d.vec4f });

/** The axes along a face's two sides, by its direction, as `sidesOf` gives them on the GPU. */
const sidesOn = (direction: number) => {
  const [axis, against] = [direction >> 1, direction & 1];
  return [(axis + 1 + against) % 3, (axis + 2 - against) % 3] as const;
};

/** Creates an empty ghost. Laying one sends its faces once; a frame draws them with one call. */
export function create(root: TgpuRoot) {
  const faces = root.createBuffer(d.arrayOf(d.vec4f, FACES)).$usage('storage');
  const read = faces.as('readonly');
  /** How far the faces sent are drawn from where they were laid, as the aim moved since. */
  const offset = root.createUniform(d.vec3f);
  const shifted = [0, 0, 0];
  /** Each face's cell, and its direction, tone and outlined sides packed in `w`. */
  const records = new Float32Array(FACES * 4);
  /** The faces laid so far, and those sent, which a frame draws. */
  let count = 0;
  let shown = 0;

  const face = (x: number, y: number, z: number, direction: number, tone: number, edges: number) => {
    if (count >= FACES) return;
    records.set([x, y, z, direction | (tone << 3) | (edges << 6)], count++ * 4);
  };

  /** Lays the faces of one layer of a box's cells, as `cells` does. */
  function layer(min: readonly number[], size: readonly number[], tones: Uint8Array, solid: (x: number, y: number, z: number) => boolean, y: number) {
    const [sx, , sz] = size as [number, number, number];
    const strides = [1, sx * sz, sx];
    for (let z = 1; z < sz - 1; z++) {
      for (let x = 1; x < sx - 1; x++) {
        const at = x + sx * (z + sz * y);
        const tone = tones[at]!;
        if (!tone) continue;
        for (let direction = 0; direction < 6; direction++) {
          const out = (direction & 1 ? -1 : 1) * strides[direction >> 1]!;
          if (tones[at + out] === tone) continue;
          const [dx, dy, dz] = STEPS[direction]!;
          if (tone === Tone.add && !tones[at + out] && solid(min[0]! + x + dx, min[1]! + y + dy, min[2]! + z + dz)) continue;
          let edges = 0;
          sidesOn(direction).forEach((axis, n) => {
            for (const [bit, sign] of [[0, -1], [1, 1]] as const) {
              const beside = at + sign * strides[axis]!;
              if (tones[beside] !== tone || tones[beside + out] === tone) edges |= 1 << (n * 2 + bit);
            }
          });
          face(min[0]! + x, min[1]! + y, min[2]! + z, direction, tone, edges);
        }
      }
    }
  }

  return {
    /** How many faces the ghost shows. */
    get count() {
      return shown;
    },
    clear() {
      count = 0;
    },

    /**
     * Lays the faces of a box of cells, a tone each or 0, from `min` across `size` with x
     * fastest, then z, then y, a layer of y at a time: each face of a toned cell whose neighbour
     * has another tone, outlined along each side where the face beside it does not go on. A cell
     * added shows no face against land that stays, which would show through it. The box's outer
     * cells show nothing.
     */
    *cells(min: readonly number[], size: readonly number[], tones: Uint8Array, solid: (x: number, y: number, z: number) => boolean) {
      for (let y = 1; y < size[1]! - 1; y++) {
        layer(min, size, tones, solid, y);
        yield;
      }
    },

    /**
     * Lays a sheet over each column at its height, outlined where the column beside holds none at
     * that height: a top and, for the eye under it, a bottom.
     */
    *sheets(columns: ReadonlyMap<number, readonly [x: number, z: number, height: number]>, keyOf: (x: number, z: number) => number, tone: number) {
      let laid = 0;
      for (const [x, z, height] of columns.values()) {
        if (++laid % 256 === 0) yield;
        let edges = 0;
        // A top's sides run along z, then x
        [[0, 1], [1, 0]].forEach(([dx, dz], n) => {
          for (const [bit, sign] of [[0, -1], [1, 1]] as const) {
            const beside = columns.get(keyOf(x + sign * dx!, z + sign * dz!));
            if (!beside || Math.abs(beside[2] - height) > 0.01) edges |= 1 << (n * 2 + bit);
          }
        });
        face(x, height - 1, z, 2, tone, edges);
        // The bottom's sides run along x, then z
        face(x, height, z, 3, tone, ((edges & 3) << 2) | (edges >> 2));
      }
    },

    /** Draws the faces sent moved by cells along each axis, until the next shift. */
    shift(x: number, y: number, z: number) {
      if (x === shifted[0] && y === shifted[1] && z === shifted[2]) return;
      shifted.splice(0, 3, x, y, z);
      offset.write(d.vec3f(x, y, z));
    },

    /** Sends the faces laid to the GPU, which frames draw from then on. */
    send() {
      if (count > 0) root.device.queue.writeBuffer(root.unwrap(faces), 0, records, 0, count * 4);
      shown = count;
    },

    drawing: passes.drawing({
      label: 'brush ghost',
      Vertex: Face,
      at: (vertexIndex: number, instanceIndex: number) => {
        'use gpu';
        const record = read.$[instanceIndex];
        const code = d.u32(record.w);
        const direction = code & 7;
        const tone = (code >>> 3) & 7;
        const edges = code >>> 6;
        const across = cornerOf(vertexIndex);
        const along = sidesOf(direction);
        const normal = d.vec3f(towards(direction));
        const out = (normal + 1) * 0.5 * d.vec3f(AXES.$[direction >>> 1]) + d.vec3f(AXES.$[along.x]) * across.x + d.vec3f(AXES.$[along.y]) * across.y;
        // Sheets stand up off their plane whichever way they face
        const world = record.xyz + offset.$ + out + std.select(normal, d.vec3f(0, 1, 0), tone >= Tone.water) * LIFTS.$[tone];
        return Face({
          position: cameras.current.$.viewProjection * d.vec4f(world, 1),
          across,
          edges: d.vec4f(d.f32(edges & 1), d.f32((edges >>> 1) & 1), d.f32((edges >>> 2) & 1), d.f32((edges >>> 3) & 1)),
          tone: d.f32(tone),
        });
      },
      pixelOf: (face) => {
        'use gpu';
        // Pixels to each outlined side, the others far off
        const width = std.max(std.fwidth(face.across), d.vec2f(1e-5));
        const apart = d.vec4f(face.across.x / width.x, (1 - face.across.x) / width.x, face.across.y / width.y, (1 - face.across.y) / width.y) + (1 - face.edges) * 1e4;
        const near = std.min(std.min(apart.x, apart.y), std.min(apart.z, apart.w));
        const dark = 1 - std.smoothstep(1.2, 2.2, near);
        const light = 1 - std.smoothstep(2.6, 4.2, near);
        const tone = TONES.$[d.u32(face.tone + 0.5)];
        const alpha = std.max(tone.w, std.max(light * 0.85, dark * 0.9));
        // The pass blends premultiplied colour
        return Seen({ color: d.vec4f(std.mix(tone.xyz, d.vec3f(0.03), dark) * alpha, alpha) });
      },
      color: passes.shaded,
      translucent: true,
      primitive: { cullMode: 'back' },
      draw: (pass) => pass.draw(6, shown),
    }),

    destroy() {
      faces.destroy();
    },
  };
}
