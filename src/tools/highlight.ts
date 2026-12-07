import { cameras, passes } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import { AXES, cornerOf, sidesOf, towards } from '../render/faces.ts';

const AimUniform = d.struct({ cell: d.vec4f, face: d.vec4f });
const Edge = d.struct({ position: d.vec4f, across: d.vec2f, aimed: d.f32 });
const Seen = d.struct({ color: d.vec4f });

export function create(root: TgpuRoot) {
  // Uniform w components encode target found and face placeable
  const target = root.createUniform(AimUniform);

  return {
    aim(at: { x: number; y: number; z: number; nx?: number; ny?: number; nz?: number; found: boolean }, placeable = false) {
      target.write({
        cell: [at.x, at.y, at.z, at.found ? 1 : 0],
        face: [at.nx ?? 0, at.ny ?? 0, at.nz ?? 0, at.found && placeable ? 1 : 0],
      });
    },

    drawing: passes.drawing({
      label: 'aim',
      Vertex: Edge,
      at: (vertexIndex: number, _instanceIndex: number) => {
        'use gpu';
        const direction = std.intdiv(vertexIndex, 6);
        const across = cornerOf(vertexIndex);
        const along = sidesOf(direction);
        const normal = d.vec3f(towards(direction));
        const out =
          (normal + 1) * 0.5 * d.vec3f(AXES.$[direction >>> 1]) + d.vec3f(AXES.$[along.x]) * across.x + d.vec3f(AXES.$[along.y]) * across.y;
        // Expand slightly to avoid z-fighting with the block
        const world = target.$.cell.xyz + 0.5 + (out - 0.5) * 1.006;
        const aimed = d.f32(std.dot(normal, target.$.face.xyz) > 0.5 && target.$.face.w > 0.5);
        return Edge({
          position: cameras.current.$.viewProjection * d.vec4f(world, 1) * target.$.cell.w,
          across,
          aimed,
        });
      },
      pixelOf: (edge) => {
        'use gpu';
        const rim = std.max(std.abs(edge.across.x - 0.5), std.abs(edge.across.y - 0.5)) * 2;
        const dark = std.smoothstep(0.91, 0.96, rim);
        const inner = std.smoothstep(0.83, 0.89, rim) * (1 - dark) * edge.aimed;
        const alpha = std.saturate(dark * 0.72 + inner * 0.42);
        return Seen({ color: d.vec4f(d.vec3f(0.14, 0.14, 0.13) * inner, alpha) });
      },
      color: passes.shaded,
      translucent: true,
      depthStencil: { depthWriteEnabled: false, depthCompare: 'greater-equal' },
      primitive: { cullMode: 'back' },
      draw: (pass) => pass.draw(36),
    }),

    destroy() {
      target.buffer.destroy();
    },
  };
}
