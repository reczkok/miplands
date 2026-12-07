import { instances, materials, meshPool } from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { d, type TgpuRoot } from 'typegpu';
import { quat } from 'wgpu-matrix';
import type { Charge } from './blasts.ts';

/** Charges past this many are not drawn */
const MOST = 28;

/** Dark iron shell with faint heat in `tint` when `glow` is 0, otherwise a glowing fuse band */
const ChargeKind = instances.define('Charge', {
  host: { glow: d.f32, tint: d.vec3f },
  material: (pixel) => {
    'use gpu';
    const g = pixel.instance.glow;
    if (g > 0.01) return materials.glow(pixel.instance.tint, g);
    const body = materials.glossy(d.vec3f(0.11, 0.11, 0.12), 0.42);
    body.metallic = 0.65;
    body.emission = d.vec3f(pixel.instance.tint);
    return body;
  },
});

export function create(root: TgpuRoot) {
  const body = meshes.icosphere({ radius: 0.31, segments: 2 });
  const band = meshes.torus({ radius: 0.33, tube: 0.055, ringSegments: 22, tubeSegments: 6 });
  const pool = meshPool.create(root, meshPool.roomFor([body, band]));
  const shapes = [pool.add(body), pool.add(band)] as const;
  const set = instances.create(root, pool, { kind: ChargeKind, capacity: MOST * 2 });
  const slots = Array.from({ length: MOST }, () => [set.add(shapes[0], { scale: 0 }), set.add(shapes[1], { scale: 0 })] as const);
  const { position, scale, rotation, glow, tint } = set.fields;
  const spin = quat.create();
  let time = 0;
  let lastActive = 0;

  return {
    renderer: set.renderer(),
    get active() {
      return lastActive > 0;
    },

    update(charges: readonly Readonly<Charge>[], dt: number) {
      if (charges.length === 0 && lastActive === 0) return;
      time += dt;
      let count = 0;
      for (const charge of charges) {
        const pair = slots[count++];
        if (!pair) break;
        const [bodyId, bandId] = pair;
        const [x, y, z] = charge.position as [number, number, number];
        const size = charge.big ? 2.65 : 1;
        const lift = charge.resting ? (charge.big ? 0.72 : 0.24) : 0;
        const hotWindow = charge.big ? 3.2 : 1.1;
        const urgency = charge.big && !charge.resting ? 0.15 : Math.min(1, Math.max(0, 1 - charge.fuse / hotWindow));
        const rate = 6 + urgency * 26;
        const pulse = 0.5 + 0.5 * Math.sin(time * rate);
        const swell = size * (1 + urgency * pulse * (charge.big ? 0.12 : 0.09));

        if (charge.resting) {
          quat.fromEuler(charge.big ? 0.15 : 0.22, time * (charge.big ? 0.4 : 0.6), 0, 'xyz', spin);
        } else {
          const speed = Math.hypot(charge.velocity[0]!, charge.velocity[1]!, charge.velocity[2]!);
          const pitch = Math.atan2(charge.velocity[1]!, Math.max(0.1, Math.hypot(charge.velocity[0]!, charge.velocity[2]!)));
          const yaw = Math.atan2(charge.velocity[0]!, charge.velocity[2]!);
          quat.fromEuler(time * (charge.big ? 2.4 : 6.5) + pitch, yaw, time * (speed * 0.12), 'xyz', spin);
        }

        position.set(bodyId, x, y + lift, z);
        position.set(bandId, x, y + lift, z);
        scale.set(bodyId, swell * (charge.big ? 0.94 : 1), swell * (charge.big ? 1.32 : 1), swell * (charge.big ? 0.94 : 1));
        scale.set(bandId, swell, swell, swell);
        rotation.write(bodyId, spin);
        rotation.write(bandId, spin);

        // The band pulses faster and brighter, from amber towards hot gold, as the fuse runs down
        const shellHeat = urgency * urgency * (0.08 + 0.14 * pulse);
        glow.set(bodyId, 0);
        tint.set(bodyId, shellHeat * 1.2, shellHeat * 0.3, shellHeat * 0.05);

        const bandGlow = (charge.big ? 2.4 : 1.7) + urgency * (4.2 + 4.0 * pulse);
        glow.set(bandId, bandGlow);
        tint.set(bandId, 1, 0.42 + 0.48 * urgency * (0.5 + 0.5 * pulse), 0.08 + 0.54 * urgency * urgency * pulse);
      }

      for (let i = count; i < lastActive; i++) {
        scale.set(slots[i]![0], 0, 0, 0);
        scale.set(slots[i]![1], 0, 0, 0);
      }
      set.flush();
      lastActive = count;
    },

    destroy() {
      set.destroy();
      pool.destroy();
    },
  };
}
