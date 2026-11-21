import { instances, meshPool } from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import type { TgpuRoot } from 'typegpu';
import { quat } from 'wgpu-matrix';
import { cellOf, type House } from './houses.ts';

/**
 * What the town holds that is finer than a cell, as rows of one instance set: the scaffold's poles
 * and boards round the house being built with its beams and stones laid by, the hearth's fire and
 * the woodpile's logs; and a warm glow over each window seen from past the volume, where the land's
 * columns no longer hold a wall's windows.
 */

type V3 = [number, number, number];

/** Rows at most: scaffold, fire, logs and stock, and window glows. */
const CAPACITY = 640;
/** Nearer than this the window cells show their own light, and the glows stand aside. */
const GLOWS_FROM = 52;
const POLE = 0.16;
const BOARD = 0.09;
const WOOD: V3 = [0.24, 0.15, 0.08];
const WEATHERED: V3 = [0.3, 0.24, 0.17];
const BARK: V3 = [0.13, 0.085, 0.05];
const STONE: V3 = [0.32, 0.3, 0.28];
const FLAMES: V3[] = [
  [6, 2.4, 0.5],
  [5, 1.6, 0.25],
  [7, 3.6, 1.1],
];
const WINDOW_GLOW: V3 = [2.2, 1.05, 0.38];
const UP: V3 = [0, 1, 0];

export function create(root: TgpuRoot) {
  const cube = meshes.box();
  const log = meshes.cylinder({ radius: 0.5, height: 1, radialSegments: 10 });
  const pool = meshPool.create(root, meshPool.roomFor([cube, log]));
  const box = pool.add(cube);
  const round = pool.add(log);
  const set = instances.create(root, pool, { capacity: CAPACITY });
  const { scale, emission } = set.fields;
  const spin = quat.create();
  const along = [0, 0, 0] as V3;
  const fire: { id: instances.Id; size: V3; heat: V3; phase: number }[] = [];
  const glows: { id: instances.Id; at: V3; shown: boolean; facing: ReturnType<typeof quat.create> }[] = [];
  let lit = -1;

  /** A block from `a` to `b`, `w` by `d` across. */
  const beam = (a: readonly number[], b: readonly number[], w: number, d: number, color: V3, mesh = box) => {
    along[0] = b[0]! - a[0]!;
    along[1] = b[1]! - a[1]!;
    along[2] = b[2]! - a[2]!;
    const length = Math.hypot(...along);
    quat.rotationTo(UP, [along[0] / length, along[1] / length, along[2] / length], spin);
    return set.add(mesh, { position: [(a[0]! + b[0]!) / 2, (a[1]! + b[1]!) / 2, (a[2]! + b[2]!) / 2], rotation: [...spin], scale: [w, length, d], color, roughness: 0.85 });
  };

  return {
    renderer: set.renderer(),

    /**
     * Stands a scaffold round a house being built: poles at its corners and along its front and a
     * side, ledgers, a walk of boards a storey up along the front, a ladder, and beams and stones
     * laid by in front of it.
     */
    scaffold(house: House) {
      const { plot, floor } = house;
      /** A point in the plot's cells, `u` across and `v` back from the middle of its first cell. */
      const world = (u: number, y: number, v: number): V3 => {
        const [x, z] = cellOf(plot, u, v);
        return [x + 0.5, y, z + 0.5];
      };
      const [W, D] = [plot.width, plot.depth];
      const top = floor + 5.2;
      const out = -0.85;
      const posts: [number, number][] = [];
      for (let u = out; u <= W - 1 - out + 0.01; u += (W - 1 - 2 * out) / Math.max(1, Math.round((W - 1 - 2 * out) / 2.5))) posts.push([u, out]);
      for (let v = out + 2.5; v <= D - 1 - out + 0.01; v += 2.5) posts.push([W - 1 - out, v]);
      for (const [u, v] of posts) beam(world(u, floor - 1, v), world(u, top, v), POLE, POLE, WEATHERED);
      for (const y of [floor + 1.6, floor + 2.85, floor + 4.6]) {
        beam(world(out, y, out), world(W - 1 - out, y, out), POLE * 0.8, POLE * 0.8, WEATHERED);
        beam(world(W - 1 - out, y, out), world(W - 1 - out, y, D - 1 - out), POLE * 0.8, POLE * 0.8, WEATHERED);
      }
      // The walk: boards laid along the front a storey up, its top where the builders stand
      for (const v of [out - 0.15, out + 0.2]) beam(world(out - 0.3, floor + 2.95, v), world(W - 1 - out + 0.3, floor + 2.95, v), 0.33, BOARD, WOOD);
      // A brace across the front, and a ladder up to the walk at its left end
      beam(world(out, floor - 1, out), world(out + 2.5, floor + 2.85, out), POLE * 0.7, POLE * 0.7, WEATHERED);
      const [l0, l1] = [world(out - 0.4, floor - 1, out - 1.2), world(out - 0.4, floor + 3.6, out - 0.2)];
      for (const s of [-0.25, 0.25]) beam([l0[0] + s, l0[1], l0[2]], [l1[0] + s, l1[1], l1[2]], 0.08, 0.08, WOOD);
      for (let k = 1; k < 9; k++) {
        const t = k / 9;
        const at = [l0[0] + (l1[0] - l0[0]) * t, l0[1] + (l1[1] - l0[1]) * t, l0[2] + (l1[2] - l0[2]) * t];
        beam([at[0]! - 0.27, at[1]!, at[2]!], [at[0]! + 0.27, at[1]!, at[2]!], 0.05, 0.05, WOOD);
      }
      // Beams laid by, and a heap of stones for the next courses
      const ground = house.door[1];
      for (let n = 0; n < 5; n++) beam(world(plot.door - 2.5, ground + 0.1 + Math.floor(n / 3) * 0.2, -3 - (n % 3) * 0.25 - Math.floor(n / 3) * 0.12), world(plot.door + 1.5, ground + 0.1 + Math.floor(n / 3) * 0.2, -3 - (n % 3) * 0.25 - Math.floor(n / 3) * 0.12), 0.2, 0.2, WOOD);
      for (let n = 0; n < 7; n++) {
        const at = world(plot.door + 2.6 + (n % 3) * 0.45, ground + 0.2 + Math.floor(n / 3) * 0.35, -3.2 - (n % 2) * 0.4);
        set.add(box, { position: at, scale: [0.42, 0.36, 0.4], rotation: [...quat.fromAxisAngle(UP, n * 0.7, spin)], color: STONE, roughness: 0.9 });
      }
    },

    /** Lights a fire on the hearth's coals: three flickering tongues and a few logs. */
    fire(at: readonly number[]) {
      const [x, y, z] = at as V3;
      for (let n = 0; n < 4; n++) {
        const a = (n / 4) * Math.PI;
        beam([x - Math.cos(a) * 0.55, y + 0.12, z - Math.sin(a) * 0.55], [x + Math.cos(a) * 0.55, y + 0.12, z + Math.sin(a) * 0.55], 0.16, 0.16, BARK, round);
      }
      FLAMES.forEach((heat, n) => {
        const size: V3 = [0.3 - n * 0.06, 0.6 - n * 0.12, 0.3 - n * 0.06];
        fire.push({ id: set.add(box, { position: [x, y + 0.4, z], scale: size, color: [1, 0.6, 0.2], emission: heat }), size, heat, phase: n * 2.1 });
      });
    },

    /** Stacks a woodpile of logs at a cell, lying along x or z. */
    woodpile(at: readonly number[], alongX: boolean) {
      const [x, y, z] = [at[0]! + 0.5, at[1]!, at[2]! + 0.5];
      const rows = [4, 3, 2];
      rows.forEach((count, row) => {
        for (let n = 0; n < count; n++) {
          const off = (n - (count - 1) / 2) * 0.42;
          const lift = y + 0.21 + row * 0.36;
          const [a, b]: [V3, V3] = alongX ? [[x - 0.9, lift, z + off], [x + 0.9, lift, z + off]] : [[x + off, lift, z - 0.9], [x + off, lift, z + 0.9]];
          beam(a, b, 0.4, 0.4, n % 2 ? BARK : [BARK[0] * 1.2, BARK[1] * 1.15, BARK[2]], round);
        }
      });
    },

    /** Gives each window a glow for when it is seen from past the volume. */
    windows(houses: readonly House[]) {
      for (const house of houses) {
        for (const window of house.windows) {
          const facing = quat.fromAxisAngle(UP, Math.atan2(window.out[0], window.out[1]), quat.create());
          glows.push({ id: set.add(box, { position: window.at, rotation: [...facing], scale: 0, color: [0.02, 0.02, 0.02], emission: WINDOW_GLOW }), at: window.at, shown: false, facing });
        }
      }
    },

    /** Flickers the fire and shows the windows' glows from afar, as lit as `dusk` says. */
    update(time: number, dusk: number, eye: readonly number[]) {
      for (const flame of fire) {
        const flicker = 0.75 + 0.25 * Math.sin(time * 11 + flame.phase) * Math.sin(time * 7.3 + flame.phase * 1.7);
        scale.set(flame.id, flame.size[0], flame.size[1] * flicker, flame.size[2]);
        emission.set(flame.id, flame.heat[0] * flicker, flame.heat[1] * flicker, flame.heat[2] * flicker);
      }
      const shading = Math.round(dusk * 32) / 32;
      for (const glow of glows) {
        const far = Math.hypot(glow.at[0] - eye[0]!, glow.at[1] - eye[1]!, glow.at[2] - eye[2]!);
        const show = shading > 0 && far > GLOWS_FROM;
        if (show) scale.set(glow.id, 0.85, 0.85, 0.16);
        else if (glow.shown) scale.set(glow.id, 0, 0, 0);
        if (show && shading !== lit) emission.set(glow.id, WINDOW_GLOW[0] * shading, WINDOW_GLOW[1] * shading, WINDOW_GLOW[2] * shading);
        glow.shown = show;
      }
      lit = shading;
      set.flush();
    },

    destroy() {
      set.destroy();
      pool.destroy();
    },
  };
}
