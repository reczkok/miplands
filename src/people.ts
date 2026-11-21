import { instances, meshPool, type gltf, type images } from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import type { TgpuRoot } from 'typegpu';
import { quat } from 'wgpu-matrix';
import type { Carry, Figure } from './walkers.ts';

export type { Figure } from './walkers.ts';

/**
 * The town's people, drawn as rows of one instance set and posed on the CPU each frame from the
 * walkers' state. Two looks, for comparing: (a) Kenney's Blocky Characters (CC0), each split into
 * legs, torso, arms and head, swung by a walk of our own; (b) round figures after Elementa's
 * critters, a ball of a body on two jointed legs with eyes, arms and a sprout.
 */

/** Kenney's characters' parts, by node name. */
export const PARTS = ['leg-left', 'leg-right', 'torso', 'arm-left', 'arm-right', 'head'] as const;
type Part = (typeof PARTS)[number];

export interface Characters {
  models: readonly gltf.ModelData<Part>[];
  /** Decodes the models' images where `createImageBitmap` is missing, as on dawn.node. */
  decode?: images.Decode;
}

type V = [number, number, number];
type Q = ReturnType<typeof quat.create>;
type Id = instances.Id;

/** A Kenney character's scale: 2.7 units tall to about 1.65 cells. */
const KENNEY = 0.61;
/** How far a leg and an arm swing in a stride, in radians. */
const SWING = { leg: 0.55, arm: 0.45 };
/** The items' colours: a beam's raw timber, a bucket's staves and band, a basket's wicker, a lantern's frame and its flame. */
const TIMBER: V = [0.32, 0.2, 0.1];
const STAVES: V = [0.22, 0.13, 0.07];
const WICKER: V = [0.42, 0.3, 0.14];
const IRON: V = [0.05, 0.05, 0.05];
const FLAME: V = [4.5, 2.1, 0.7];
const LANTERN_GLASS: V = [1, 0.8, 0.5];
/** The round figures' coats: soft colours that read against turf, daub and thatch. */
const COATS: V[] = [
  [0.75, 0.32, 0.36],
  [0.85, 0.62, 0.18],
  [0.22, 0.5, 0.55],
  [0.42, 0.3, 0.62],
  [0.82, 0.42, 0.2],
  [0.55, 0.62, 0.3],
  [0.85, 0.75, 0.6],
];

const vec = (x = 0, y = 0, z = 0): V => [x, y, z];
const set = (out: V, x: number, y: number, z: number) => ((out[0] = x), (out[1] = y), (out[2] = z), out);

export function create(root: TgpuRoot, count: number, look: 'a' | 'b', characters?: Characters) {
  const cube = meshes.box();
  const ball = meshes.icosphere({ radius: 0.5, segments: 2 });
  const models = look === 'a' ? (characters?.models ?? []) : [];
  if (look === 'a' && !models.length) throw new Error('People `a` need Kenney\'s characters: pass `characters` in the scene\'s options');
  const partsOf = models.map((model) => PARTS.map((name) => model.parts[name]));
  const pool = meshPool.create(root, { ...meshPool.roomFor([cube, ball, ...partsOf.flat()]), decode: characters?.decode });
  const box = pool.add(cube);
  const round = pool.add(ball);
  const added = partsOf.map((parts) => parts.map((part) => pool.add(part)));
  const PER = look === 'a' ? 6 + 3 : 13 + 3;
  const set_ = instances.create(root, pool, { capacity: count * PER });
  const { position, rotation, scale, color, emission } = set_.fields;
  const DARK: V = [0, 0, 0];

  /** Each person's rows: its body's parts, then three for what it carries. */
  const rows = Array.from({ length: count }, (_, n) => {
    if (look === 'a') {
      const parts = added[n % added.length]!.map((model) => set_.add(model, { scale: 0 }));
      return { body: parts, items: [0, 1, 2].map(() => set_.add(box, { scale: 0 })) };
    }
    const coat = COATS[n % COATS.length]!;
    const dark: V = [coat[0] * 0.35, coat[1] * 0.35, coat[2] * 0.35];
    const colours: V[] = [coat, [0.95, 0.93, 0.9], [0.95, 0.93, 0.9], IRON, IRON, dark, dark, dark, dark, coat, coat, [0.25, 0.5, 0.15], [0.3, 0.62, 0.18]];
    const body = colours.map((c, k) => set_.add(k === 0 || k === 1 || k === 2 || k === 3 || k === 4 || k === 12 ? round : box, { scale: 0, color: c, roughness: 0.75 }));
    return { body, items: [0, 1, 2].map(() => set_.add(box, { scale: 0 })) };
  });
  const shown = new Array<boolean>(count).fill(false);

  const turn = quat.create();
  const spin = quat.create();
  const local = quat.create();
  const p = vec();
  const q = vec();
  const r = vec();
  const fwd = vec();
  const side = vec();
  const hip = vec();
  const foot = vec();
  const knee = vec();
  const along = vec();
  const bendWay = vec();
  const mid = vec();
  const UP: V = [0, 1, 0];

  /** A point `x` to its left, `y` up and `z` ahead of a figure's feet, turned with it. */
  const at = (f: Figure, x: number, y: number, z: number, out: V) => set(out, f.x + side[0] * x + fwd[0] * z, f.y + y, f.z + side[2] * x + fwd[2] * z);
  const put = (id: Id, where: V, rotated: Q, sx: number, sy: number, sz: number) => {
    position.write(id, where);
    rotation.write(id, rotated);
    scale.set(id, sx, sy, sz);
  };
  /** A block from `a` to `b`, `w` thick. */
  const bone = (id: Id, a: V, b: V, w: number) => {
    set(along, b[0] - a[0], b[1] - a[1], b[2] - a[2]);
    const reach = Math.hypot(...along) || 1e-6;
    set(along, along[0] / reach, along[1] / reach, along[2] / reach);
    quat.rotationTo(UP, along, spin);
    put(id, set(mid, (a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2), spin, w, reach + w * 0.4, w);
  };
  /** The knee between a hip and a foot, bent forward. */
  const kneeOf = (a: V, b: V, length: number, out: V) => {
    const reach = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
    const lift = Math.sqrt(Math.max(0, length * length - (reach / 2) ** 2));
    return set(out, (a[0] + b[0]) / 2 + bendWay[0] * lift, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2 + bendWay[2] * lift);
  };

  /** What a figure carries, held at `hand` (or on the shoulder for a beam), lit at dusk if a lantern. */
  function item(rowsOf: Id[], f: Figure, hand: V, shoulder: V) {
    const [a, b, c] = rowsOf as [Id, Id, Id];
    for (const id of rowsOf) scale.set(id, 0, 0, 0);
    quat.fromAxisAngle(UP, f.heading, turn);
    switch (f.carry as Carry) {
      case 'beam':
        put(a, shoulder, turn, 0.16, 0.16, 2.6);
        color.write(a, TIMBER);
        emission.write(a, DARK);
        break;
      case 'bucket':
        put(a, set(p, hand[0], hand[1] - 0.22, hand[2]), turn, 0.3, 0.32, 0.3);
        put(b, set(q, hand[0], hand[1] - 0.12, hand[2]), turn, 0.33, 0.05, 0.33);
        color.write(a, STAVES);
        emission.write(a, DARK);
        color.write(b, IRON);
        emission.write(b, DARK);
        break;
      case 'basket':
        put(a, set(p, hand[0], hand[1] - 0.15, hand[2]), turn, 0.4, 0.26, 0.32);
        color.write(a, WICKER);
        emission.write(a, DARK);
        break;
      case 'lantern':
        put(a, set(p, hand[0], hand[1] - 0.2, hand[2]), turn, 0.16, 0.2, 0.16);
        put(b, set(q, hand[0], hand[1] - 0.07, hand[2]), turn, 0.2, 0.04, 0.2);
        put(c, set(r, hand[0], hand[1] - 0.33, hand[2]), turn, 0.2, 0.04, 0.2);
        color.write(a, LANTERN_GLASS);
        emission.write(a, FLAME);
        color.write(b, IRON);
        emission.write(b, DARK);
        color.write(c, IRON);
        emission.write(c, DARK);
        break;
    }
  }

  /** Kenney's figure: legs and arms swung about their pivots, the arms raised to hold what it carries. */
  function poseKenney(n: number, f: Figure) {
    const parts = partsOf[n % partsOf.length]!;
    const ids = rows[n]!.body;
    quat.fromAxisAngle(UP, f.heading, turn);
    const stride = Math.sin(f.phase) * f.moving;
    const work = f.working ? Math.sin(f.phase * 0.5 + f.seed * 9) : 0;
    let hand = vec();
    let shoulder = vec();
    parts.forEach((part, k) => {
      const name = PARTS[k]!;
      const [px, py, pz] = part.position;
      let swing = 0;
      if (name === 'leg-left') swing = stride * SWING.leg;
      if (name === 'leg-right') swing = -stride * SWING.leg;
      if (name === 'arm-left') swing = f.carry === 'beam' ? -2.3 : f.carry === 'none' ? -stride * SWING.arm : f.carry === 'basket' ? -0.9 : -0.25;
      if (name === 'arm-right') swing = f.working ? -1.4 - 0.5 * work : stride * SWING.arm;
      quat.fromAxisAngle([1, 0, 0], swing, local);
      quat.multiply(turn, local, spin);
      quat.multiply(spin, part.rotation, spin);
      // Kenney's figures face +z with their left at +x, which turns with them to `side`
      at(f, px * KENNEY, py * KENNEY, pz * KENNEY, p);
      put(ids[k]!, p, spin, KENNEY, KENNEY, KENNEY);
      if (name === 'arm-left') {
        const down = 0.95 * KENNEY;
        hand = at(f, px * KENNEY, py * KENNEY - Math.cos(swing) * down, pz * KENNEY - Math.sin(swing) * down, vec());
        shoulder = at(f, px * KENNEY * 1.25, (py + 0.15) * KENNEY, pz * KENNEY, vec());
      }
    });
    item(rows[n]!.items, f, hand, shoulder);
  }

  /** The round figure: a ball of a body over two stepping legs, eyes and a sprout, arms reaching to what it holds. */
  function poseRound(n: number, f: Figure) {
    const ids = rows[n]!.body;
    quat.fromAxisAngle(UP, f.heading, turn);
    const step = Math.sin(f.phase) * f.moving;
    const bob = Math.abs(Math.cos(f.phase)) * 0.07 * f.moving;
    const work = f.working ? Math.sin(f.phase * 0.5 + f.seed * 9) : 0;
    const height = 0.98 + bob;
    put(ids[0]!, at(f, 0, height, 0, p), turn, 0.86, 0.92, 0.8);
    // Eyes, white with dark pupils, set towards the front
    for (const s of [-1, 1]) {
      put(ids[s < 0 ? 1 : 2]!, at(f, s * 0.15, height + 0.14, 0.33, p), turn, 0.19, 0.22, 0.12);
      put(ids[s < 0 ? 3 : 4]!, at(f, s * 0.15, height + 0.13, 0.39, p), turn, 0.09, 0.11, 0.06);
    }
    // Legs: each foot planted and lifted in turn under its hip, the knee bent forward
    set(bendWay, fwd[0], 0, fwd[2]);
    for (const s of [-1, 1]) {
      const swing = s * step;
      at(f, s * 0.17, height - 0.36, 0, hip);
      at(f, s * 0.19, Math.max(0, swing) * 0.16, swing * 0.32, foot);
      kneeOf(hip, foot, 0.36, knee);
      const k = s < 0 ? 5 : 7;
      bone(ids[k]!, hip, knee, 0.11);
      bone(ids[k + 1]!, knee, foot, 0.1);
    }
    // Arms: from the shoulders to where the hands are, holding up or swinging
    let hand = vec();
    for (const s of [-1, 1]) {
      const shoulderAt = at(f, s * 0.4, height + 0.02, 0, vec());
      const reach = s < 0 ? (f.carry === 'beam' ? [0.45, 0.42, 0.05] : f.carry === 'none' ? [0.5, -0.3, -step * 0.15] : [0.5, -0.32, 0.18]) : f.working ? [0.42, 0.1 + 0.25 * work, 0.32] : [0.5, -0.3, step * 0.15];
      const handAt = at(f, s * reach[0]!, height + reach[1]!, reach[2]!, vec());
      bone(ids[s < 0 ? 9 : 10]!, shoulderAt, handAt, 0.09);
      if (s < 0) hand = handAt;
    }
    // A sprout on top: a stalk and a leaf
    const tip = at(f, 0, height + 0.66, 0.02, vec());
    bone(ids[11]!, at(f, 0, height + 0.42, 0, p), tip, 0.05);
    put(ids[12]!, tip, turn, 0.22, 0.09, 0.15);
    item(rows[n]!.items, f, hand, at(f, -0.32, height + 0.48, 0, vec()));
  }

  return {
    renderer: set_.renderer(),
    /** Poses each figure near enough to see, the eye at `eye`. */
    update(figures: readonly Figure[], _eye: readonly number[]) {
      for (let n = 0; n < count; n++) {
        const f = figures[n];
        if (!f) {
          if (shown[n]) for (const id of [...rows[n]!.body, ...rows[n]!.items]) scale.set(id, 0, 0, 0);
          shown[n] = false;
          continue;
        }
        set(fwd, Math.sin(f.heading), 0, Math.cos(f.heading));
        set(side, Math.cos(f.heading), 0, -Math.sin(f.heading));
        if (look === 'a') poseKenney(n, f);
        else poseRound(n, f);
        shown[n] = true;
      }
      set_.flush();
    },
    destroy() {
      set_.destroy();
      pool.destroy();
    },
  };
}
