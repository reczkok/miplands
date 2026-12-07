import { cameras, passes } from '@typegpu/kit';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { Class, LEAP, type Plan, SPAN } from './level.ts';

// Split the preview at each column’s water surface. Draw submerged faces before water
// composition and exposed faces afterwards so each fragment blends once

const Shelf = d.struct({ at: d.vec4i, look: d.vec4f });
const COLUMNS = d.arrayOf(d.vec4i, SPAN * SPAN);
// Integer fields reach the pixel flat-interpolated
const Face = d.struct({ position: d.vec4f, world: d.vec3f, pad: d.vec2f, across: d.vec2f, kind: d.i32, side: d.u32, water: d.f32 });

const STEP = 8;
const STEEP = 9;
// Each column can contribute a top, four boundary walls and four internal risers
const QUADS = 9;
const Seen = d.struct({ color: d.vec4f });

const OUT = tgpu.const(d.arrayOf(d.vec2i, 4), [d.vec2i(1, 0), d.vec2i(-1, 0), d.vec2i(0, 1), d.vec2i(0, -1)]);

export function create(root: TgpuRoot) {
  const shelf = root.createUniform(Shelf);
  const columns = root.createReadonly(COLUMNS);
  let count = 0;

  const columnAt = (i: number, j: number) => {
    'use gpu';
    let column = d.vec4i(0, Class.out, 0, 0);
    if (i >= 0 && j >= 0 && i < shelf.$.at.z && j < shelf.$.at.w) column = std.copy(columns.$[j * shelf.$.at.z + i]);
    return column;
  };
  const leftAt = (column: d.v4i) => {
    'use gpu';
    let height = column.x;
    if (column.y === Class.keep || column.y === Class.cut || column.y === Class.fill) height = column.w;
    return height;
  };

  const at = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    const width = shelf.$.at.z;
    const i = d.i32(instanceIndex) % width;
    const j = std.intdiv(d.i32(instanceIndex), width);
    const column = columnAt(i, j);
    const top = d.f32(column.x);
    const level = d.f32(column.w);
    let kind = column.y;
    const quad = std.intdiv(vertexIndex, 6);
    const corner = vertexIndex % 6;
    const u = d.f32(corner === 1 || corner === 2 || corner === 4);
    const v = d.f32(corner === 2 || corner === 4 || corner === 5);
    const x = d.f32(shelf.$.at.x + i);
    const z = d.f32(shelf.$.at.y + j);
    let world = d.vec3f(x + u, top + 0.02, z + v);
    let shown = d.f32(1);
    if (kind === Class.out) shown = 0;
    if (quad === 0) {
      // Cuts and blocked columns preview the original top
      if (kind === Class.keep || kind === Class.fill) world = d.vec3f(x + u, level + 0.02, z + v);
    } else {
      const out = OUT.$[(quad - 1) % 4];
      const beside = columnAt(i + out.x, j + out.y);
      const inside = beside.y === Class.keep || beside.y === Class.cut || beside.y === Class.fill;
      let low = top;
      let high = top;
      if (quad <= 4) {
        if (kind === Class.cut) {
          low = level;
          if (inside) low = std.max(level, d.f32(beside.x));
        }
        if (kind === Class.fill && !inside) high = level;
      } else if (inside && (kind === Class.keep || kind === Class.cut || kind === Class.fill)) {
        // Emit the riser from the higher of two adjacent steps
        low = d.f32(leftAt(beside));
        high = level;
        kind = std.select(d.i32(STEP), STEEP, high - low > LEAP);
      }
      shown *= d.f32(high > low);
      const along = d.vec2f(-out.y, out.x);
      const middle = d.vec2f(x + 0.5, z + 0.5) + d.vec2f(out) * 0.51;
      const end = middle + along * (0.5 - u);
      world = d.vec3f(end.x, std.mix(low, high, v), end.y);
    }
    return Face({
      position: cameras.current.$.viewProjection * d.vec4f(world, 1) * shown,
      world,
      pad: d.vec2f(d.f32(i) + u, d.f32(j) + v),
      across: d.vec2f(u, v),
      kind,
      side: d.u32(quad > 0),
      water: d.f32(column.z),
    });
  };

  const lookOf = (face: d.Infer<typeof Face>, under: boolean) => {
    'use gpu';
    const wet = face.world.y < face.water;
    if (wet !== under) std.discard();
    const kind = face.kind;
    const width = std.max(std.fwidth(face.pad), d.vec2f(1e-4));
    const cell = std.abs(std.fract(face.pad + 0.5) - 0.5) / width;
    const grid = 1 - std.smoothstep(0.5, 1.5, std.min(cell.x, cell.y));
    const cellOf = std.floor(face.pad);
    const inCell = face.pad - cellOf;
    const lines = d.vec4f(inCell.x, 1 - inCell.x, inCell.y, 1 - inCell.y) / std.max(width.x, width.y);
    let rim = d.f32(1e4);
    for (let n = 0; n < 4; n++) {
      const out = OUT.$[n];
      const beside = columnAt(d.i32(cellOf.x) + out.x, d.i32(cellOf.y) + out.y);
      if (beside.y === Class.out || beside.y === Class.far) rim = std.min(rim, lines[n]);
    }
    const edge = 1 - std.smoothstep(1, 2.5, rim);
    const near = std.min(face.across, 1 - face.across) / std.max(std.fwidth(face.across), d.vec2f(1e-4));
    const outline = 1 - std.smoothstep(0.5, 1.5, std.min(near.x, near.y));
    let color = d.vec3f(0.95, 0.97, 1);
    let alpha = d.f32(0);
    if (kind === Class.fill) {
      alpha = std.max(0.16, grid * 0.7);
      if (face.side !== 0) alpha = std.max(0.2, outline * 0.85);
    } else if (kind === Class.keep) {
      alpha = grid * 0.45;
    } else if (kind === Class.cut) {
      color = d.vec3f(1, 0.42, 0.2);
      const stripe = std.fract((face.world.x + face.world.y + face.world.z) * 1.5);
      alpha = std.select(0.08, 0.5, stripe < 0.4);
      alpha = std.max(alpha, outline * 0.6);
    } else if (kind === Class.roofed || kind === Class.player) {
      color = d.vec3f(1, 0.25, 0.2);
      const cross = std.min(std.abs(face.across.x - face.across.y), std.abs(face.across.x + face.across.y - 1)) / std.max(width.x, width.y);
      alpha = (1 - std.smoothstep(1, 2.5, cross)) * 0.8;
    } else if (kind === Class.far) {
      color = d.vec3f(0.6);
    } else if (kind === STEP) {
      alpha = std.max(0.2, outline * 0.85);
    } else if (kind === STEEP) {
      color = d.vec3f(1, 0.25, 0.2);
      alpha = std.max(0.35, outline * 0.9);
    }
    if (face.side === 0) alpha = std.max(alpha, edge * 0.9);
    alpha *= shelf.$.look.x;
    if (alpha <= 0.002) std.discard();
    return Seen({ color: d.vec4f(color * alpha, alpha) });
  };

  const drawingOf = (under: boolean) =>
    passes.drawing({
      label: under ? 'level under water' : 'level',
      Vertex: Face,
      at,
      pixelOf: (face) => {
        'use gpu';
        return lookOf(face, under);
      },
      color: passes.shaded,
      translucent: true,
      depthStencil: { depthWriteEnabled: false, depthCompare: 'greater-equal' },
      draw: (pass) => {
        if (count > 0) pass.draw(QUADS * 6, count);
      },
    });

  return {
    show(plan: Plan | undefined, strength = 1) {
      if (!plan) {
        count = 0;
        return;
      }
      const { x0, z0, width, depth, levels, tops, classes, waters } = plan;
      count = width * depth;
      const words = new Int32Array(count * 4);
      for (let n = 0; n < count; n++) {
        words[n * 4] = tops[n]!;
        words[n * 4 + 1] = classes[n]!;
        words[n * 4 + 2] = waters[n]!;
        words[n * 4 + 3] = levels[n]!;
      }
      columns.buffer.write(words.buffer, { endOffset: words.byteLength });
      shelf.write({ at: [x0, z0, width, depth], look: [strength, 0, 0, 0] });
    },
    under: drawingOf(true),
    over: drawingOf(false),
    destroy() {
      columns.buffer.destroy();
      shelf.buffer.destroy();
    },
  };
}
