import { cameras, passes } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import { AXES, cornerOf, sidesOf, towards } from '../render/faces.ts';

const Edge = d.struct({ position: d.vec4f, across: d.vec2f });
const Seen = d.struct({ color: d.vec4f });

/** Creates the outline of the cell the player aims at: dark edges just over the block's own. */
export function create(root: TgpuRoot) {
  /** The cell, and whether to show it. */
  const cell = root.createUniform(d.vec4f);

  return {
    /** Shows the outline around a cell, or hides it. */
    aim(at: { x: number; y: number; z: number; found: boolean }) {
      cell.write(d.vec4f(at.x, at.y, at.z, at.found ? 1 : 0));
    },

    drawing: passes.drawing({
      label: 'aim',
      Vertex: Edge,
      at: (vertexIndex: number, _instanceIndex: number) => {
        'use gpu';
        const direction = std.intdiv(vertexIndex, 6);
        const across = cornerOf(vertexIndex);
        const along = sidesOf(direction);
        const out =
          (d.vec3f(towards(direction)) + 1) * 0.5 * d.vec3f(AXES.$[direction >>> 1]) +
          d.vec3f(AXES.$[along.x]) * across.x +
          d.vec3f(AXES.$[along.y]) * across.y;
        // A hair larger than the cell, to lie over its faces
        const world = cell.$.xyz + 0.5 + (out - 0.5) * 1.006;
        return Edge({
          position: cameras.current.$.viewProjection * d.vec4f(world, 1) * cell.$.w,
          across,
        });
      },
      pixelOf: (edge) => {
        'use gpu';
        const rim = std.max(std.abs(edge.across.x - 0.5), std.abs(edge.across.y - 0.5)) * 2;
        const line = std.smoothstep(0.9, 0.95, rim);
        return Seen({ color: d.vec4f(0, 0, 0, line * 0.65) });
      },
      color: passes.shaded,
      translucent: true,
      depthStencil: { depthWriteEnabled: false, depthCompare: 'greater-equal' },
      primitive: { cullMode: 'back' },
      draw: (pass) => pass.draw(36),
    }),

    destroy() {
      cell.buffer.destroy();
    },
  };
}
