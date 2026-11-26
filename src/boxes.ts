import { meshPool } from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import type { TgpuRoot } from 'typegpu';

/** A pool holding one unit box, which the birds, the clouds and the volumes of cubes all draw, so its bake compiles once. */
export function create(root: TgpuRoot) {
  const pool = meshPool.create(root, meshPool.roomFor([meshes.box()]));
  return { pool, box: pool.add(meshes.box()), destroy: () => pool.destroy() };
}
export type Boxes = ReturnType<typeof create>;
