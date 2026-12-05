import { cameras, passes } from '@typegpu/kit';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { Class, LEAP, type Plan, SPAN } from './level.ts';

/**
 * Level's and Grade's preview, drawn in the scene's depth: the land a plan leaves, with a grid
 * where it fills or keeps, hatched where it cuts on the tops that go, the risers on its edge and
 * between its steps, red where a step is taller than a jump, and a cross on the columns it holds.
 * One drawing goes in the main pass, before the water, for what lies under each column's water,
 * which the water then covers as it covers the bed; the other goes in the pass over the water for
 * what stands above it, so neither draws a part twice.
 */

/** Where the plan lies, its box's corner column, width and depth, and how strongly it shows: 1 when it can be applied, less while it waits or cannot. */
const Shelf = d.struct({ at: d.vec4i, look: d.vec4f });
/** A column as the preview reads it: its top before, its class, the top of the water over it and its height. */
const COLUMNS = d.arrayOf(d.vec4i, SPAN * SPAN);
const Face = d.struct({ position: d.vec4f, world: d.vec3f, pad: d.vec2f, across: d.vec2f, kind: d.f32, side: d.f32, water: d.f32 });
/** The kinds a step's riser draws as, past the classes: one the player climbs, and one taller. */
const STEP = 8;
const STEEP = 9;
/** The quads of a column: its top, its four walls on the shape's edge or over a cut, and its four risers up from a lower neighbour. */
const QUADS = 9;
const Seen = d.struct({ color: d.vec4f });

/** Each quad's four sides by `direction`, 1 to 4: the way out of the column across x and z. */
const OUT = tgpu.const(d.arrayOf(d.vec2i, 4), [d.vec2i(1, 0), d.vec2i(-1, 0), d.vec2i(0, 1), d.vec2i(0, -1)]);

export function create(root: TgpuRoot) {
  const shelf = root.createUniform(Shelf);
  const columns = root.createReadonly(COLUMNS);
  let count = 0;

  /** A column of the plan by its place in the box, or an out one past it. */
  const columnAt = (i: number, j: number) => {
    'use gpu';
    let column = d.vec4i(0, Class.out, 0, 0);
    if (i >= 0 && j >= 0 && i < shelf.$.at.z && j < shelf.$.at.w) column = std.copy(columns.$[j * shelf.$.at.z + i]);
    return column;
  };
  /** The height a column leaves the land at: its own where the plan changes or keeps it, else its top. */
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
    const quad = std.intdiv(vertexIndex, d.u32(6));
    const corner = vertexIndex % 6;
    // Two triangles over the unit square
    const u = std.select(d.f32(0), d.f32(1), corner === 1 || corner === 2 || corner === 4);
    const v = std.select(d.f32(0), d.f32(1), corner === 2 || corner === 4 || corner === 5);
    const x = d.f32(shelf.$.at.x + i);
    const z = d.f32(shelf.$.at.y + j);
    let world = d.vec3f(x + u, top + 0.02, z + v);
    let shown = d.f32(1);
    if (kind === Class.out) shown = 0;
    if (quad === 0) {
      // The top: the land at its height where the plan keeps or fills it, the old top where it cuts or holds it
      if (kind === Class.keep || kind === Class.fill) world = d.vec3f(x + u, level + 0.02, z + v);
    } else {
      const out = OUT.$[(quad - 1) % 4];
      const beside = columnAt(i + out.x, j + out.y);
      const inside = beside.y === Class.keep || beside.y === Class.cut || beside.y === Class.fill;
      let low = top;
      let high = top;
      if (quad <= 4) {
        // A wall: a cut's over its height and its neighbour's top, a fill's on the shape's edge
        if (kind === Class.cut) {
          low = level;
          if (inside) low = std.max(level, d.f32(beside.x));
        }
        if (kind === Class.fill && !inside) high = level;
      } else if (inside && (kind === Class.keep || kind === Class.cut || kind === Class.fill)) {
        // A riser up from a lower neighbour in the shape to this column's height
        low = d.f32(leftAt(beside));
        high = level;
        kind = std.select(d.i32(STEP), d.i32(STEEP), high - low > LEAP);
      }
      shown = shown * std.select(d.f32(0), d.f32(1), high > low);
      // Across the side from one end to the other, wound to face out
      const along = d.vec2f(d.f32(-out.y), d.f32(out.x));
      const middle = d.vec2f(x + 0.5, z + 0.5) + d.vec2f(out) * 0.51;
      const end = middle + along * (0.5 - u);
      world = d.vec3f(end.x, std.mix(low, high, v), end.y);
    }
    return Face({
      position: cameras.current.$.viewProjection * d.vec4f(world, 1) * shown,
      world,
      pad: d.vec2f(d.f32(i) + u, d.f32(j) + v),
      across: d.vec2f(u, v),
      kind: d.f32(kind),
      side: std.select(d.f32(0), d.f32(1), quad > 0),
      water: d.f32(column.z),
    });
  };

  /** A face's colour, premultiplied, as the part over or under each column's water shows it. */
  const lookOf = (face: d.Infer<typeof Face>, under: boolean) => {
    'use gpu';
    const wet = face.world.y < face.water;
    if (wet !== under) std.discard();
    const kind = d.i32(face.kind + 0.5);
    const width = std.max(std.fwidth(face.pad), d.vec2f(1e-4));
    // Lines on the cells' edges, and stronger on the pad's own
    const cell = std.abs(std.fract(face.pad + 0.5) - 0.5) / width;
    const grid = 1 - std.smoothstep(0.5, 1.5, std.min(cell.x, cell.y));
    // The shape's own edge, where a top meets a column outside it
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
      if (face.side > 0.5) alpha = std.max(0.2, outline * 0.85);
    } else if (kind === Class.keep) {
      alpha = grid * 0.45;
    } else if (kind === Class.cut) {
      color = d.vec3f(1, 0.42, 0.2);
      const stripe = std.fract((face.world.x + face.world.y + face.world.z) * 1.5);
      alpha = std.select(d.f32(0.08), d.f32(0.5), stripe < 0.4);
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
    if (face.side < 0.5) alpha = std.max(alpha, edge * 0.9);
    alpha = alpha * shelf.$.look.x;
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
    /** Shows a plan, how strongly, or nothing. */
    show(plan: Plan | undefined, strength = 1) {
      if (!plan) {
        count = 0;
        return;
      }
      const { x0, z0, width, depth, levels, tops, classes, waters } = plan;
      count = width * depth;
      const words = new Int32Array(count * 4);
      for (let n = 0; n < count; n++) words.set([tops[n]!, classes[n]!, waters[n]!, levels[n]!], n * 4);
      columns.buffer.write(words.buffer, { endOffset: words.byteLength });
      shelf.write({ at: d.vec4i(x0, z0, width, depth), look: d.vec4f(strength, 0, 0, 0) });
    },
    /** Under the water, in the main pass; and over it. */
    under: drawingOf(true),
    over: drawingOf(false),
    destroy() {
      columns.buffer.destroy();
      shelf.buffer.destroy();
    },
  };
}
