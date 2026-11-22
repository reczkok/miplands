import { instances, meshPool, type gltf, type images } from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import type { TgpuRoot } from 'typegpu';
import { quat } from 'wgpu-matrix';
import { looks } from './look.ts';
import type { Carry, Figure } from './walkers.ts';

export type { Figure } from './walkers.ts';

/**
 * The town's people, Kenney's Blocky Characters (CC0) each split into legs, torso, arms and head,
 * drawn as rows of one instance set and posed on the CPU each frame from the walkers' state, swung
 * by a walk of our own.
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
const FLAME: V = [1.5, 0.7, 0.23];
const LANTERN_GLASS: V = [1, 0.8, 0.5];
/** A log's bark, a quarried stone, a sheaf's straw and its band, a fish's scales, a tool's handle and its iron. */
const BARK: V = [0.24, 0.15, 0.08];
const QUARRIED: V = [0.42, 0.41, 0.39];
const STRAW: V = [0.6, 0.48, 0.22];
const BAND: V = [0.3, 0.22, 0.1];
const SCALES: V = [0.42, 0.47, 0.52];
const HANDLE: V = [0.36, 0.25, 0.13];
const STEEL: V = [0.22, 0.22, 0.24];
/** The water in a full bucket, a barrow's boards and its wheel. */
const DRAWN: V = [0.16, 0.34, 0.42];
const BOARDS: V = [0.4, 0.27, 0.14];
const WHEEL: V = [0.12, 0.08, 0.05];
/** The rows a figure's load or tool takes at most: a yoke, and a rope, bucket and water at each end. */
const ITEMS = 7;
/** The tools of the trades, held in the right hand; the loads carried. */
const TOOLS = new Set<Carry>(['axe', 'pick', 'hoe', 'sickle', 'rod']);
/**
 * With the `people` look: heads a little large, held things larger than life, and a load or tool
 * for each role read by its outline: a hammer for a builder at work, a yoke of two buckets for
 * water, a basket on the head for errands.
 */
const BIG = { head: 1.22, item: 1.35 };
const vec = (x = 0, y = 0, z = 0): V => [x, y, z];
const set = (out: V, x: number, y: number, z: number) => ((out[0] = x), (out[1] = y), (out[2] = z), out);

/** Rows for up to `count` people, the most the town will hold. */
export function create(root: TgpuRoot, count: number, characters: Characters) {
  const cube = meshes.box();
  // Kenney's small textures magnified texel by texel, so faces and shirts stay crisp up close
  const sharp = (part: gltf.PartData): gltf.PartData => ({
    ...part,
    meshes: part.meshes.map((mesh) => ({
      ...mesh,
      material: { ...mesh.material, textures: Object.fromEntries(Object.entries(mesh.material.textures).map(([slot, texture]) => [slot, texture && { ...texture, sampler: { ...texture.sampler, magFilter: 'nearest' } }])) },
    })),
  });
  const partsOf = characters.models.map((model) => PARTS.map((name) => sharp(model.parts[name])));
  const pool = meshPool.create(root, { ...meshPool.roomFor([cube, ...partsOf.flat()]), decode: characters.decode });
  const box = pool.add(cube);
  const added = partsOf.map((parts) => parts.map((part) => pool.add(part)));
  const set_ = instances.create(root, pool, { capacity: count * (PARTS.length + ITEMS) });
  const { position, rotation, scale, color, emission } = set_.fields;
  const DARK: V = [0, 0, 0];

  /** Each person's rows: its body's parts, then `ITEMS` for what it carries. */
  const rows = Array.from({ length: count }, (_, n) => ({
    body: added[n % added.length]!.map((model) => set_.add(model, { scale: 0 })),
    items: Array.from({ length: ITEMS }, () => set_.add(box, { scale: 0 })),
  }));
  const shown = Array.from({ length: count }, () => false);

  const turn = quat.create();
  const spin = quat.create();
  const local = quat.create();
  const p = vec();
  const q = vec();
  const fwd = vec();
  const side = vec();
  const UP: V = [0, 1, 0];

  /** A point `x` to its left, `y` up and `z` ahead of a figure's feet, turned with it. */
  const at = (f: Figure, x: number, y: number, z: number, out: V) => set(out, f.x + side[0] * x + fwd[0] * z, f.y + y, f.z + side[2] * x + fwd[2] * z);
  const put = (id: Id, where: V, rotated: Q, sx: number, sy: number, sz: number) => {
    position.write(id, where);
    rotation.write(id, rotated);
    scale.set(id, sx, sy, sz);
  };
  /** A box along from `a` to `b`, `w` by `d` across. */
  const along = vec();
  const lay = (id: Id, a: V, b: V, w: number, d: number, tint: V) => {
    set(along, b[0] - a[0], b[1] - a[1], b[2] - a[2]);
    const length = Math.hypot(...along) || 1;
    quat.rotationTo(UP, [along[0] / length, along[1] / length, along[2] / length], local);
    put(id, set(p, (a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2), local, w, length, d);
    color.write(id, tint);
    emission.write(id, DARK);
  };
  const tinted = (id: Id, tint: V) => {
    color.write(id, tint);
    emission.write(id, DARK);
  };

  /**
   * What a figure carries: a load held at `hand` or on `shoulder`, lit at dusk if a lantern, or on
   * its head at `crown`; or a tool in the right hand at `grip`, its handle running along `handle`, a
   * way in the world.
   */
  function item(rowsOf: Id[], f: Figure, hand: V, shoulder: V, grip: V, handle: V, crown: V) {
    const [a, b, c, e, g, h, i] = rowsOf as [Id, Id, Id, Id, Id, Id, Id];
    for (const id of rowsOf) scale.set(id, 0, 0, 0);
    quat.fromAxisAngle(UP, f.heading, turn);
    /** A point `t` along the handle from the grip, and `s` across it in the swing's plane. */
    const out = (t: number, s: number, into: V) => {
      const [ux, uy, uz] = handle;
      // Across the handle in the plane of the figure's facing and up: the handle crossed with its side
      const [cx, cy, cz] = [uy * side[2], uz * side[0] - ux * side[2], -uy * side[0]];
      return set(into, grip[0] + ux * t + cx * s, grip[1] + uy * t + cy * s, grip[2] + uz * t + cz * s);
    };
    const tip = vec();
    if (f.carry === 'bucket' || f.carry === 'yoke') {
      // A yoke across the shoulders, a bucket on a rope at each end, full of water coming home
      const k = looks('people') ? BIG.item : 1.15;
      const sway = Math.sin(f.phase) * f.moving * 0.05;
      quat.fromAxisAngle(UP, f.heading + Math.PI / 2, spin);
      const [sx, sy, sz] = [shoulder[0] - side[0] * 0.18, shoulder[1] + 0.06, shoulder[2] - side[2] * 0.18];
      put(a, set(p, sx, sy, sz), spin, 0.08, 0.08, 1.7);
      tinted(a, HANDLE);
      for (const [rope, pail, water, out] of [[b, c, e, 0.78], [g, h, i, -0.78]] as const) {
        const [ex, ez] = [sx + side[0] * out + fwd[0] * sway, sz + side[2] * out + fwd[2] * sway];
        put(rope, set(p, ex, sy - 0.25, ez), turn, 0.03, 0.5, 0.03);
        tinted(rope, BAND);
        put(pail, set(p, ex, sy - 0.66, ez), turn, 0.36 * k, 0.36 * k, 0.36 * k);
        tinted(pail, STAVES);
        if (f.carry === 'yoke') continue;
        put(water, set(p, ex, sy - 0.66 + 0.17 * k, ez), turn, 0.3 * k, 0.04, 0.3 * k);
        tinted(water, DRAWN);
      }
      return;
    }
    if (f.carry === 'barrow') {
      // A barrow pushed ahead: a tray of boards on a wheel, its handles in the hands, stones heaped in it
      const roll = f.phase * 0.8;
      put(a, at(f, 0, 0.62, 1.2, p), turn, 0.8, 0.34, 1.0);
      tinted(a, BOARDS);
      quat.fromAxisAngle(side, roll, local);
      quat.multiply(local, turn, spin);
      put(b, at(f, 0, 0.27, 1.82, p), spin, 0.14, 0.52, 0.52);
      tinted(b, WHEEL);
      lay(c, hand, at(f, 0.32, 0.66, 0.72, q), 0.07, 0.07, HANDLE);
      lay(e, grip, at(f, -0.32, 0.66, 0.72, q), 0.07, 0.07, HANDLE);
      put(g, at(f, 0.12, 0.92, 1.05, p), turn, 0.36, 0.3, 0.34);
      put(h, at(f, -0.14, 0.9, 1.38, q), turn, 0.32, 0.28, 0.36);
      tinted(g, QUARRIED);
      tinted(h, QUARRIED);
      return;
    }
    if (looks('people')) {
      const k = BIG.item;
      if (f.carry === 'beam') {
        put(a, shoulder, turn, 0.2, 0.2, 3.1);
        tinted(a, TIMBER);
        return;
      }
      if (f.carry === 'basket') {
        put(a, set(p, crown[0], crown[1] + 0.16 * k, crown[2]), turn, 0.5 * k, 0.26 * k, 0.42 * k);
        tinted(a, WICKER);
        return;
      }
      if (f.carry === 'hammer') {
        // A hammer in the working hand, its head out past the fist
        put(a, set(p, grip[0] + fwd[0] * 0.18, grip[1] - 0.02, grip[2] + fwd[2] * 0.18), turn, 0.06, 0.06, 0.5);
        put(b, set(q, grip[0] + fwd[0] * 0.42, grip[1] - 0.02, grip[2] + fwd[2] * 0.42), turn, 0.28, 0.14, 0.12);
        tinted(a, HANDLE);
        tinted(b, IRON);
        return;
      }
    }
    switch (f.carry as Carry) {
      case 'beam':
        put(a, shoulder, turn, 0.16, 0.16, 2.6);
        tinted(a, TIMBER);
        break;
      case 'log':
        put(a, shoulder, turn, 0.3, 0.3, 1.5);
        tinted(a, BARK);
        break;
      case 'sheaf':
        put(a, shoulder, turn, 0.34, 0.34, 1.25);
        put(b, shoulder, turn, 0.38, 0.38, 0.1);
        tinted(a, STRAW);
        tinted(b, BAND);
        break;
      case 'stone':
        put(a, at(f, 0, 0.98, 0.42, p), turn, 0.44, 0.34, 0.38);
        tinted(a, QUARRIED);
        break;
      case 'fish':
        // Two hung from the hand on a cord, a little apart
        for (const [id, s] of [[a, -0.07], [b, 0.08]] as const) {
          put(id, set(q, hand[0] + side[0] * s, hand[1] - 0.24, hand[2] + side[2] * s), turn, 0.07, 0.34, 0.12);
          tinted(id, SCALES);
        }
        break;
      case 'basket':
        put(a, set(p, hand[0], hand[1] - 0.15, hand[2]), turn, 0.4, 0.26, 0.32);
        tinted(a, WICKER);
        break;
      case 'lantern':
        put(a, set(p, hand[0], hand[1] - 0.2, hand[2]), turn, 0.16, 0.2, 0.16);
        put(b, set(q, hand[0], hand[1] - 0.07, hand[2]), turn, 0.2, 0.04, 0.2);
        put(c, set(p, hand[0], hand[1] - 0.33, hand[2]), turn, 0.2, 0.04, 0.2);
        color.write(a, LANTERN_GLASS);
        emission.write(a, FLAME);
        tinted(b, IRON);
        tinted(c, IRON);
        break;
      case 'axe':
        lay(a, out(-0.15, 0, vec()), out(0.85, 0, tip), 0.06, 0.06, HANDLE);
        lay(b, out(0.72, -0.04, vec()), out(0.72, 0.3, vec()), 0.09, 0.24, STEEL);
        break;
      case 'pick':
        lay(a, out(-0.15, 0, vec()), out(0.85, 0, tip), 0.06, 0.06, HANDLE);
        lay(b, out(0.82, -0.32, vec()), out(0.82, 0.32, vec()), 0.07, 0.07, STEEL);
        break;
      case 'hoe':
        lay(a, out(-0.3, 0, vec()), out(1.2, 0, tip), 0.05, 0.05, HANDLE);
        lay(b, out(1.15, 0, vec()), out(1.15, 0.26, vec()), 0.05, 0.2, STEEL);
        break;
      case 'sickle':
        lay(a, out(-0.05, 0, vec()), out(0.28, 0, tip), 0.05, 0.05, HANDLE);
        lay(b, out(0.26, 0, vec()), out(0.4, 0.28, vec()), 0.04, 0.05, STEEL);
        lay(c, out(0.4, 0.28, vec()), out(0.6, 0.18, vec()), 0.04, 0.05, STEEL);
        break;
      case 'rod':
        lay(a, out(-0.2, 0, vec()), out(2.4, 0, tip), 0.04, 0.04, HANDLE);
        if (f.working) lay(b, tip, set(q, tip[0], f.y - 0.6, tip[2]), 0.012, 0.012, LANTERN_GLASS);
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
    const tool = TOOLS.has(f.carry);
    const onShoulder = f.carry === 'beam' || f.carry === 'log' || f.carry === 'sheaf';
    const hand = vec();
    const shoulder = vec();
    const grip = vec();
    const handle = vec();
    const crown = vec();
    const big = looks('people');
    parts.forEach((part, k) => {
      const name = PARTS[k]!;
      const [px, py, pz] = part.position;
      let swing = 0;
      if (name === 'leg-left') swing = stride * SWING.leg;
      if (name === 'leg-right') swing = -stride * SWING.leg;
      if (name === 'arm-left') {
        swing = onShoulder ? -2.3 : f.carry === 'stone' ? -1.15 : f.carry === 'barrow' ? -0.55 : f.carry === 'bucket' || f.carry === 'yoke' ? -2.6 : f.carry === 'none' || tool ? -stride * SWING.arm : f.carry === 'basket' ? (big ? -2.9 : -0.9) : -0.25;
        // Both hands to the haft of a chopping axe or pick
        if (f.working && (f.carry === 'axe' || f.carry === 'pick')) swing = -1.5 - 0.9 * work;
      }
      if (name === 'arm-right') {
        if (f.carry === 'stone') swing = -1.15;
        else if (f.carry === 'barrow') swing = -0.55;
        else if (!tool) swing = f.working ? -1.4 - 0.5 * work : stride * SWING.arm;
        else if (!f.working) swing = -2.5;
        else if (f.carry === 'axe' || f.carry === 'pick') swing = -1.5 - 0.9 * work;
        else if (f.carry === 'hoe') swing = -0.9 - 0.35 * work;
        else if (f.carry === 'sickle') swing = -0.7 - 0.45 * work;
        else swing = -0.85 + 0.05 * work;
      }
      quat.fromAxisAngle([1, 0, 0], swing, local);
      quat.multiply(turn, local, spin);
      quat.multiply(spin, part.rotation, spin);
      // Kenney's figures face +z with their left at +x, which turns with them to `side`
      at(f, px * KENNEY, py * KENNEY, pz * KENNEY, p);
      const size = big && name === 'head' ? KENNEY * BIG.head : KENNEY;
      put(ids[k]!, p, spin, size, size, size);
      if (name === 'head') at(f, px * KENNEY, py * KENNEY + 1.0 * size, pz * KENNEY, crown);
      const down = 0.95 * KENNEY;
      if (name === 'arm-left') {
        at(f, px * KENNEY, py * KENNEY - Math.cos(swing) * down, pz * KENNEY - Math.sin(swing) * down, hand);
        at(f, px * KENNEY * 1.25, (py + 0.15) * KENNEY, pz * KENNEY, shoulder);
      }
      if (name === 'arm-right') {
        at(f, px * KENNEY, py * KENNEY - Math.cos(swing) * down, pz * KENNEY - Math.sin(swing) * down, grip);
        // A tool at rest lies back over the shoulder; at work its handle runs on from the arm, bent forward
        const bend = f.carry === 'rod' ? -1.42 : f.carry === 'hoe' ? 0.4 : -0.6;
        const a = f.working ? swing + bend : 0.55;
        const [uy, uz] = f.working ? [-Math.cos(a), -Math.sin(a)] : [Math.cos(a), -Math.sin(a)];
        set(handle, fwd[0] * uz, uy, fwd[2] * uz);
      }
    });
    item(rows[n]!.items, f, hand, shoulder, grip, handle, crown);
  }

  return {
    renderer: set_.renderer(),
    /** Poses each figure near enough to see, the eye at `eye`. */
    update(figures: readonly Figure[], _eye: readonly number[]) {
      for (let n = 0; n < count; n++) {
        const f = figures[n];
        if (!f || f.inside) {
          if (shown[n]) for (const id of [...rows[n]!.body, ...rows[n]!.items]) scale.set(id, 0, 0, 0);
          shown[n] = false;
          continue;
        }
        set(fwd, Math.sin(f.heading), 0, Math.cos(f.heading));
        set(side, Math.cos(f.heading), 0, -Math.sin(f.heading));
        poseKenney(n, f);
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
