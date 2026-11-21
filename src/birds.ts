import { instances, materials, meshPool } from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { d, type TgpuRoot } from 'typegpu';
import { quat, vec3 } from 'wgpu-matrix';
import type { Air, Thermal } from './air.ts';

/** Birds riding each of the nearest `COLUMNS` warm columns, `FLOCK` to a column. */
const COLUMNS = 4;
const FLOCK = 4;
const COUNT = COLUMNS * FLOCK;
/** How fast a bird flies, in cells a second, and how far it banks into its circle. */
const SPEED = 10;
const BANK = 0.42;

/** A dark bird against the sky, its back a little lighter. */
const Bird = instances.define('Bird', {
  material: (point) => {
    'use gpu';
    return materials.matte(d.vec3f(0.05, 0.045, 0.04) + d.vec3f(0.03, 0.025, 0.02) * point.normal.y);
  },
});

type Triple = readonly [number, number, number];
/** A body, then two wings hinged at its sides, in a bird flying along +x. */
const BODY: Triple = [0.62, 0.14, 0.16];
const WING: Triple = [0.34, 0.035, 1.05];
const SHOULDER = 0.07;
const UP: Triple = [0, 1, 0];
const SIDES = [1, -1] as const;

/**
 * Creates the birds: a few circling in each warm column near the eye, holding their wings in a
 * shallow V and flapping now and then. They show the player where the air rises.
 */
export function create(root: TgpuRoot, air: Air) {
  const shape = meshes.box();
  const pool = meshPool.create(root, meshPool.roomFor([shape]));
  const box = pool.add(shape);
  const set = instances.create(root, pool, { kind: Bird, capacity: COUNT * 3 });
  const fields = set.fields;
  const birds = Array.from({ length: COUNT }, (_, i) => ({
    parts: [0, 1, 2].map(() => set.add(box, { scale: 0 })),
    column: undefined as Thermal | undefined,
    shown: 0,
    radius: 14 + ((i * 7) % 5) * 4,
    height: 30 + ((i * 11) % 7) * 18,
    phase: i * 2.4,
  }));
  let time = 0;

  const turn = quat.create();
  const wing = quat.create();
  const point = vec3.create();
  const at: [number, number, number] = [0, 0, 0];
  const wingCenter: [number, number, number] = [0, 0, 0];

  return {
    renderer: set.renderer(),

    /** Moves the birds on around the warm columns near a point. */
    update(dt: number, x: number, z: number) {
      time += dt;
      const columns = air.thermals(x, z);
      for (let i = 0; i < birds.length; i++) {
        const bird = birds[i]!;
        const column = columns[Math.floor(i / FLOCK)];
        // A bird whose column changes fades out, and in again over the new one
        if (column !== bird.column) {
          bird.shown = Math.max(0, bird.shown - dt * 2);
          if (bird.shown === 0) bird.column = column;
        } else bird.shown = Math.min(1, bird.shown + dt * 0.7);
        if (!bird.column || bird.shown === 0) {
          for (const part of bird.parts) fields.scale.set(part, 0, 0, 0);
          continue;
        }
        const { x: cx, z: cz, base } = bird.column;
        const way = Math.floor(i / FLOCK) % 2 ? 1 : -1;
        const angle = bird.phase + (way * SPEED * time) / bird.radius;
        const climb = Math.sin(time * 0.05 + bird.phase) * 25;
        at[0] = cx + Math.cos(angle) * bird.radius;
        at[1] = base + bird.height + climb;
        at[2] = cz + Math.sin(angle) * bird.radius;
        // It flies along its circle, banked into it
        const heading = angle + (way * Math.PI) / 2;
        quat.fromAxisAngle(UP, -heading, turn);
        quat.rotateX(turn, way * BANK, turn);
        const flapping = Math.max(0, Math.sin(time * 0.7 + bird.phase * 3) - 0.75) * 4;
        const beat = Math.sin(time * 13 + bird.phase) * 0.7 * flapping;
        const scale = bird.shown;
        const body = bird.parts[0]!;
        fields.position.write(body, at);
        fields.rotation.write(body, turn);
        fields.scale.set(body, BODY[0] * scale, BODY[1] * scale, BODY[2] * scale);
        for (const side of SIDES) {
          // Each wing hinges at the body's side, raised in a shallow V and beating
          const raised = -side * (0.16 + beat);
          quat.rotateX(turn, raised, wing);
          wingCenter[2] = side * (SHOULDER + WING[2] / 2);
          vec3.transformQuat(wingCenter, wing, point);
          vec3.mulScalar(point, scale, point);
          vec3.add(point, at, point);
          const id = bird.parts[side > 0 ? 1 : 2]!;
          fields.position.write(id, point);
          fields.rotation.write(id, wing);
          fields.scale.set(id, WING[0] * scale, WING[1] * scale, WING[2] * scale);
        }
      }
      set.flush();
    },

    destroy() {
      set.destroy();
      pool.destroy();
    },
  };
}
