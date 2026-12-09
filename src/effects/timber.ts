import { cameras, passes, type Frame } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRenderCommands, type TgpuRoot } from 'typegpu';
import type { Boxes } from '../render/boxes.ts';
import { AXES, axisOf, cornerOf, Felled, FELLED, planeOf, sidesOf, towards, TWIGS_FADE, type Faces } from '../render/faces.ts';
import { MARGIN, SHELTER, SHELTER_LAYERS, SHELTER_RISE, type Terrain } from '../terrain/terrain.ts';
import { leafy, VOLUME } from '../world/cells.ts';
import { GROVE } from '../world/land.ts';
import * as chunksOf from './chunks.ts';
import { BOX, INFO, type Plan } from './felling.ts';
import type { Shedding } from './leaves.ts';
import type { Motes } from './motes.ts';

export type { Bursting, Ground } from './chunks.ts';

/**
 * Felled trees topple whole, as rigid bodies of the boxes they stood in, then break into the
 * chunks `chunks.ts` throws. A tree's boxes keep the look of the cells and twigs it stood in, so
 * the frame its cells leave the volume draws it as it stood: `faces.felled` shades a box as the
 * volume or the twigs shaded its cells, and the sky it had there is copied out of the shelter
 * field before the field is filled without it
 */

/** Trees toppling at once, and their boxes */
const TREES = 8;
const BOXES = 16384;
/** A tree's copy of the shelter field, a column of texels wider each side so its edges clamp as the field's do */
const SLOT = SHELTER + 2;

/**
 * A toppling tree as an inverted pendulum: pull in cells per second squared over a lever this
 * share of its height, the least lean the pull counts so it starts, the creak it starts with in
 * radians per second, more when a blast knocks it, and the furthest it turns finding no ground
 */
const TOPPLE = { pull: 9.5, lever: 0.55, least: 0.045, creak: [0.05, 0.08], knocked: 0.22, most: Math.PI / 2 + 0.7 } as const;
/** Air drag on the turn, quadratic in the spin: a leafy crown catches the air, bare wood little */
const DRAG = { crowned: 0.36, bare: 0.06 } as const;
/** The lean from which side branches snap where they meet the ground, how near they come, and the spin each takes */
const SNAP = { from: 0.15, lift: 0.35, kept: 0.96, chunks: [2, 4], carried: 0.45 } as const;
/** Share of its turn a landing trunk keeps bouncing back, and the turn below which it lies still */
const LANDING = { kept: 0.22, still: 0.35 } as const;

/** Seconds it lies whole, then breaks up from its tip */
const LIES = 1.7;
const BREAKS = 1.05;

/**
 * Seconds the crown takes to crush once it meets the ground or water, its leaves breaking loose
 * from where it struck to its far top, as `felling.ts` keys them; where the wave ends, past the
 * last key and the shrinking a leaf takes; and where the crown stops catching the air
 */
const CROWN_BREAK = 0.72;
const CRUSH = { end: 1.2, bare: 0.6 } as const;
/** Share of the wave a leaf takes to shrink away */
const LOOSENS = 0.18;

/**
 * A hinge a blast left in the air drops under this pull, in cells per second squared, and rests
 * this near the ground; how fast it drifts out from the blast as it flies, the landing speed that
 * thuds, the share of it bounced back once, and how near the ground lying wood props it up
 */
const DROP = { pull: 22, rest: 0.08, drift: 1.4, thuds: 3, bounce: 0.15, propped: 0.3 } as const;

/** The cut's shudder: how long it lasts, how far it shakes and how fast */
const SHUDDER = { lasts: 0.55, reach: 0.04, rate: 52 } as const;

/** Leaf blades off the crown as it sweeps down, a second per radian per second, from this lean */
const RUSTLE = { rate: 30, from: 0.18, most: 6 } as const;
/** Leaf blades a crown bursts into as it crushes, by leaves and size, over so many spots a frame, and dust puffs along it */
const BURST = { least: 220, most: 560, each: 0.12, sized: 120, spots: 8, dust: [6, 10], size: [0.36, 0.48] } as const;
/** Blades shaken off at the cut */
const SHAKEN = [10, 20] as const;
/** Chunks off a tree's wood as it breaks up, by wood boxes and size; at the cut, and where the trunk lands */
const CHUNKS = { least: 28, most: 180, each: 0.8, sized: 40, hinge: [4, 7], landing: [3, 6] } as const;
/** Seconds between splinter beats as the wood breaks up */
const SPLINTERS = 0.07;

const Pose = d.struct({
  /** The hinge in world cells, and 1 while the tree draws */
  pivot: d.vec4f,
  turn: d.vec4f,
  /** Where the hinge has moved, and how far the crown has crushed, its leaves keyed under this breaking loose */
  offset: d.vec4f,
  /** How far the wood has broken up, its keys under this gone; how far the crown's shade has lifted; 1 where its fine twigs show */
  state: d.vec4f,
  /** The volume's lowest corner, its floor in `y`, when its sky was copied */
  frozen: d.vec4f,
});
const Poses = d.struct({ trees: d.arrayOf(Pose, TREES) });
const POSE = 20;

/** `center` from the hinge and when wood breaks off in `w`, `size`, `origin` where it stood; a leaf's trunk in the two `w`s; `info` as `felling.ts` packs it */
const Box = d.struct({ center: d.vec4f, size: d.vec4f, origin: d.vec4f, info: d.vec4u });

export interface Juice {
  readonly motes: Pick<Motes, 'broke' | 'landed' | 'splash'>;
  shed(x: number, y: number, z: number, kind: number, count: number, options?: Shedding): void;
}

/** What the felling of one tree asks of its cause */
export interface Felling {
  /** A blast knocked it, so it starts faster */
  readonly knocked: boolean;
  /** A thud at `at` of `strength`, 0 to 1 */
  thud(at: readonly number[], strength: number): void;
  /** Whether it stands again, as when an undo brings its cells back */
  standing(): boolean;
}

const enum Phase {
  falling,
  lying,
  breaking,
}

interface Body {
  readonly plan: Plan;
  readonly felling: Felling;
  readonly slot: number;
  first: number;
  /** The way it turns about, along the ground across its fall */
  readonly axis: readonly [number, number];
  readonly lever: number;
  phase: Phase;
  angle: number;
  spin: number;
  age: number;
  /** Whether its crown still catches the air */
  crowned: boolean;
  /** Whether its crown has met the ground and is crushing, how far, its outer leaves broken loose so far and blades owed them */
  shattering: boolean;
  crownBreak: number;
  leafBroken: number;
  owedLeaves: number;
  /** Dust puffs or splashes along the crushing crown, made and to make */
  dusted: number;
  readonly dust: number;
  /** The middle of its outer leaves from the hinge */
  readonly crownMiddle: readonly [number, number, number];
  /** How far its hinge has dropped and drifted out along its fall, and how fast, and whether it has bounced */
  drop: number;
  dropVel: number;
  drift: number;
  driftVel: number;
  bounced: boolean;
  landed: number;
  lies: number;
  splinter: number;
  broken: number;
  owedChunks: number;
  owedBlades: number;
  beat: number;
  /** 1 for each of the plan's side branches that has snapped */
  readonly snapped: Uint8Array;
  /** Still on the frame its cells leave, so that frame draws it as it stood */
  still: boolean;
}

/** Four zero bytes to hide a snapped branch's faces with */
const ZERO_U32 = new Uint32Array(1);
const ORIGIN = [0, 0, 0] as const;

const between = ([low, high]: readonly [number, number]) => low + Math.random() * (high - low);
/** The middle of `points`, three floats each, or the origin for none */
const middleOf = (points: Float32Array) => {
  const middle: [number, number, number] = [0, 0, 0];
  const count = points.length / 3;
  for (let n = 0; n < points.length; n++) middle[n % 3]! += points[n]! / count;
  return middle;
};

export function create(
  root: TgpuRoot,
  boxes: Boxes,
  faces: Pick<Faces, 'timber' | 'felled'>,
  terrain: Pick<Terrain, 'shelters' | 'fieldIn' | 'origins' | 'floor'>,
  ground: chunksOf.Ground,
  juice: Juice,
  twigs: () => boolean,
) {
  const chunks = chunksOf.create(root, boxes, faces, ground, juice);
  const { felled } = faces;

  const boxRows = root.createBuffer(d.arrayOf(Box, BOXES)).$usage('storage');
  const boxesRead = boxRows.as('readonly');

  const poses = root.createUniform(Poses);
  const poseRows = new Float32Array(TREES * POSE);

  const frozen = root
    .createTexture({ size: [SLOT * TREES, SHELTER, SHELTER_LAYERS], dimension: '3d', format: 'rgba8unorm' })
    .$usage('storage', 'sampled');
  const freezing = frozen.createView(d.textureStorage3d('rgba8unorm', 'write-only'));
  const frozenRead = frozen.createView(d.texture3d(d.f32));
  const sheltered = terrain.shelters.createView(d.texture3d(d.f32));
  const blend = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  /** A bit for each tree whose sky to copy this frame */
  const baking = root.createUniform(d.u32);

  /** Copies the shelter field into the slots `baking` names, each with a column more each side */
  const bake = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [4, 4, 4], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= SLOT * TREES || id.y >= SHELTER || id.z >= SHELTER_LAYERS) return;
      const slot = std.intdiv(id.x, SLOT);
      if (((baking.$ >>> slot) & 1) === 0) return;
      const x = std.clamp(d.i32(id.x % SLOT) - 1, 0, SHELTER - 1);
      std.textureStore(freezing.$, id, std.textureLoad(sheltered.$, d.vec3i(x, d.i32(id.y), d.i32(id.z)), 0));
    }),
  });

  /** As `shelterInfoAt` at `point` from tree `slot`'s copy of the field */
  const heldAt = (slot: number, point: d.v3f) => {
    'use gpu';
    const origin = poses.$.trees[slot].frozen;
    const texel = (d.vec3f(point.xz - origin.xz, point.y - origin.y) - 0.5) / d.vec3f(2, 2, SHELTER_RISE);
    const x = std.clamp(texel.x, -1, SHELTER) + d.f32(slot * SLOT + 1);
    const uvw = (d.vec3f(x, texel.yz) + 0.5) / d.vec3f(SLOT * TREES, SHELTER, SHELTER_LAYERS);
    const copied = std.textureSampleLevel(frozenRead.$, blend.$, uvw, 0);
    return std.mix(d.vec4f(1, 0, 0, 0), copied, terrain.fieldIn(point));
  };

  const nowhere = () => {
    'use gpu';
    return Felled({
      position: d.vec4f(2, 2, 2, 1),
      near: d.vec3f(),
      at: d.vec3f(),
      across: d.vec2f(),
      normal: d.vec3f(0, 1, 0),
      cell: d.vec4f(),
      turn: d.vec4f(0, 0, 0, 1),
      trunk: d.vec2f(),
      look: d.vec2u(),
    });
  };
  /**
   * A corner of a felled tree's box, laid as `woods.ts` lays a twig's, turned about its hinge. A
   * face the volume hid stays hidden; thin wood fades as the world's twigs do; leaves the crushing
   * crown has broken loose and wood that has broken off draw nothing
   */
  const felledAt = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    const box = boxesRead.$[instanceIndex];
    const slot = (box.info.x >>> INFO.tree) & 7;
    const pose = poses.$.trees[slot];

    const direction = d.u32(std.intdiv(vertexIndex, 6));
    const kind = (box.info.x >>> INFO.kind) & 0x1f;
    const thin = ((box.info.x >>> INFO.thin) & 1) !== 0;
    const leaf = leafy(kind);
    const key = box.center.w;
    const crushed = pose.offset.w;

    let gone =
      pose.pivot.w < 0.5 || ((box.info.y >>> direction) & 1) === 0 || (leaf && crushed >= key + LOOSENS) || (!leaf && pose.state.x > key);
    if (thin && ((box.info.x >>> INFO.carries) & 1) === 0) {
      randf.seed3(std.floor(box.origin.xyz * 4));
      const fade = std.mix(TWIGS_FADE[0], TWIGS_FADE[1], randf.sample());
      const eye = cameras.current.$.position;
      const away = d.vec3f(box.origin.x - eye.x, std.max(eye.y - box.origin.y, 0), box.origin.z - eye.z);
      if (pose.state.z < 0.5 || std.length(away) >= fade) gone = true;
    }
    if (gone) return nowhere();

    // Wood swells a little as it is about to break off; a leaf shrinks away as the crushing crown reaches it
    const loose = std.select(d.f32(0), std.smoothstep(key, key + LOOSENS, crushed), leaf);
    const scale = std.select(1 + 0.18 * std.smoothstep(key - 0.12, key, pose.state.x), 1 - loose, leaf);

    const along = sidesOf(direction);
    const uv = cornerOf(vertexIndex);
    const size = box.size.xyz;
    const out = d.vec3f(AXES.$[axisOf(direction)]);
    const wayX = d.vec3f(AXES.$[along.x]);
    const wayY = d.vec3f(AXES.$[along.y]);
    const lift = std.select(std.dot(out, size), 0, (direction & 1) === 1);
    const corner = out * lift + wayX * (uv.x * std.dot(wayX, size)) + wayY * (uv.y * std.dot(wayY, size)) - size * 0.5;
    const at = box.origin.xyz + corner;
    // Unturned, the point is where it stood to the bit
    const still = box.center.xyz + corner;
    const turned = felled.turnedBy(pose.turn, box.center.xyz + corner * scale);
    // And sags out from its trunk as it goes, so its clump breaks loose into the leaf storm
    const off = std.select(box.center.xz, box.origin.xz - d.vec2f(box.size.w, box.origin.w), leaf && !thin);
    const outward = d.vec3f(off.x, 0, off.y) / std.max(std.length(off), 0.5);
    const sags = (felled.turnedBy(pose.turn, outward) * 0.25 - d.vec3f(0, 0.35, 0)) * loose;
    const world = at + pose.offset.xyz + (turned - still) + sags;
    const middle = box.origin.xyz + pose.offset.xyz + (felled.turnedBy(pose.turn, box.center.xyz) - box.center.xyz) + sags;
    const facing = d.vec3f(towards(direction));

    // A leaf's crown place and its face's depth; wood's corner shade; thin wood's open as the twigs'
    let shade = d.u32(0xff);
    if (!thin && leaf) shade = box.info.z | (((box.info.w >>> (16 + direction * 2)) & 3) << 6);
    else if (!thin && direction < 4) shade = (box.info.z >>> (direction * 8)) & 0xff;
    else if (!thin) shade = (box.info.w >>> ((direction - 4) * 8)) & 0xff;
    let trunk = std.select(d.vec2f(), d.vec2f(box.size.w, box.origin.w), leaf && !thin);
    if (thin && !leaf) {
      const axis = axisOf(direction);
      const placed = planeOf(box.origin.xyz, axis);
      const extent = std.abs(planeOf(size, axis));
      trunk = std.select(d.vec2f(placed.x, 1), d.vec2f(placed.y, 2), extent.x > extent.y * 2);
    }
    return Felled({
      position: cameras.current.$.viewProjection * d.vec4f(world, 1),
      near: world - cameras.current.$.position,
      at,
      across: uv,
      normal: felled.turnedBy(pose.turn, facing),
      cell: d.vec4f(middle, pose.state.y),
      turn: pose.turn,
      trunk,
      look: d.vec2u(direction | ((box.info.x >>> 3) << 3), shade),
    });
  };

  /** High-water count of boxes in use, which the draws cover */
  let top = 0;
  const flat = ['normal', 'cell', 'turn', 'trunk'] as const;
  const primitive = { cullMode: 'back' } as const;
  const draw = (pass: TgpuRenderCommands) => {
    if (top > 0) pass.draw(36, top);
  };
  const drawing = passes.drawing({
    label: 'felled trees',
    Vertex: Felled,
    at: felledAt,
    flat,
    primitive,
    cutout: felled.holeIn,
    pixelOf: (v: d.Infer<typeof Felled>) => {
      'use gpu';
      const slot = (v.look.x >>> FELLED.tree) & 7;
      return felled.pixelOf(v, heldAt(slot, v.at + d.vec3f(towards(v.look.x & 7)) * 0.5));
    },
    color: passes.shaded,
    inject: felled.inject,
    draw,
    initAsync: () => bake.initAsync(),
  });
  const caster = passes.drawing({
    label: 'felled tree shadows',
    Vertex: Felled,
    at: felledAt,
    flat,
    primitive,
    cutout: felled.castHoleIn,
    draw,
  });

  const bodies: (Body | undefined)[] = Array.from({ length: TREES }, () => undefined);
  let pending = 0;

  const upload = (body: Body) => {
    const { rows, count } = body.plan;
    const info = new Uint32Array(rows.buffer);
    for (let n = 0; n < count; n++) {
      const at = n * BOX + 12;
      info[at] = (info[at]! & ~(7 << INFO.tree)) | (body.slot << INFO.tree);
    }
    // Straight to the GPU buffer, so the 1 MiB pool keeps no host copy
    root.device.queue.writeBuffer(root.unwrap(boxRows), body.first * BOX * 4, rows, 0, count * BOX);
  };
  /** Room for `count` boxes after those in use, packing the living trees' boxes down if it must */
  const room = (count: number) => {
    const living = bodies.filter((body): body is Body => body !== undefined).sort((a, b) => a.first - b.first);
    if (living.length === 0) top = 0;
    if (top + count <= BOXES) return true;
    top = 0;
    for (const body of living) {
      body.first = top;
      top += body.plan.count;
      upload(body);
    }
    return top + count <= BOXES;
  };
  const end = (body: Body) => {
    bodies[body.slot] = undefined;
    poseRows[body.slot * POSE + 3] = 0;
    if (bodies.every((other) => other === undefined)) top = 0;
  };

  /** Writes a body's turn, its hinge's drop and drift, and the cut's shudder into its pose */
  const turn = (body: Body) => {
    const o = body.slot * POSE;
    const half = body.angle * 0.5;
    const s = Math.sin(half);
    poseRows[o + 4] = body.axis[0] * s;
    poseRows[o + 5] = 0;
    poseRows[o + 6] = body.axis[1] * s;
    poseRows[o + 7] = Math.cos(half);

    const shaking = Math.max(0, 1 - body.age / SHUDDER.lasts) * SHUDDER.reach * Math.sin(body.age * SHUDDER.rate);
    const [ax, az] = body.plan.away;
    poseRows[o + 8] = body.axis[0] * shaking + ax * body.drift;
    poseRows[o + 9] = body.drop;
    poseRows[o + 10] = body.axis[1] * shaking + az * body.drift;
  };

  /** Scratch tuples `placed` and `sweptBy` return, valid until their next call */
  const spot: [number, number, number] = [0, 0, 0];
  const motion: [number, number, number] = [0, 0, 0];
  /** Where point `n` of `p` from the hinge lies now, turned by the body */
  const placed = (body: Body, p: ArrayLike<number>, n: number): readonly [number, number, number] => {
    const { pivot } = body.plan;
    const o = body.slot * POSE;
    const qx = poseRows[o + 4]!;
    const qy = poseRows[o + 5]!;
    const qz = poseRows[o + 6]!;
    const qw = poseRows[o + 7]!;

    const x = p[n * 3]!;
    const y = p[n * 3 + 1]!;
    const z = p[n * 3 + 2]!;

    // v + 2 q × (q × v + w v)
    const cx = qy * z - qz * y + qw * x;
    const cy = qz * x - qx * z + qw * y;
    const cz = qx * y - qy * x + qw * z;
    spot[0] = pivot[0] + poseRows[o + 8]! + x + 2 * (qy * cz - qz * cy);
    spot[1] = pivot[1] + poseRows[o + 9]! + y + 2 * (qz * cx - qx * cz);
    spot[2] = pivot[2] + poseRows[o + 10]! + z + 2 * (qx * cy - qy * cx);
    return spot;
  };
  /** How fast a point `at` moves as the body turns, drops and drifts, in cells per second */
  const sweptBy = (body: Body, at: readonly number[]): readonly [number, number, number] => {
    const { pivot, away } = body.plan;
    const o = body.slot * POSE;
    const [ax, az] = body.axis;
    const rx = at[0]! - pivot[0] - poseRows[o + 8]!;
    const ry = at[1]! - pivot[1] - body.drop;
    const rz = at[2]! - pivot[2] - poseRows[o + 10]!;
    // spin × (axis × r), and the hinge's own motion
    motion[0] = -body.spin * az * ry + away[0] * body.driftVel;
    motion[1] = body.spin * (az * rx - ax * rz) - body.dropVel;
    motion[2] = body.spin * ax * ry + away[1] * body.driftVel;
    return motion;
  };
  /** The first of `points` the ground or water meets, `lift` over its middle */
  const meets = (body: Body, points: Float32Array, lift: number) => {
    for (let n = 0; n < points.length / 3; n++) {
      const [x, y, z] = placed(body, points, n);
      const floor = ground.groundAt(Math.floor(x), Math.floor(z));
      if (y - lift <= floor) return { at: [x, floor, z] as const, water: undefined };
      const water = ground.waterAt(x, y - lift, z);
      if (water !== undefined) return { at: [x, water, z] as const, water };
    }
    return undefined;
  };
  /** Dust or a splash where something lands at `at`, off the ground in its column */
  const strike = (at: readonly number[], speed: number, kind: number) => {
    const [x, z] = [Math.floor(at[0]!), Math.floor(at[2]!)];
    const floor = ground.groundAt(x, z);
    const water = ground.waterAt(at[0]!, floor + 0.5, at[2]!);
    if (water !== undefined) juice.motes.splash([at[0]!, water, at[2]!], speed);
    else juice.motes.landed([at[0]!, floor, at[2]!], speed, kind);
  };
  /** One of the outer leaves the crushing crown has not yet broken loose, if any are left */
  const leafAt = (body: Body) => body.leafBroken + Math.floor(Math.random() * (body.plan.leaves.kinds.length - body.leafBroken));

  /** The cut cracks: splinters and chunks at the notch, and a shudder of leaf blades off the crown */
  const crack = (body: Body) => {
    const { hinge, wood, size, leaves } = body.plan;
    body.felling.thud(hinge, 0.12 + size * 0.3);
    juice.motes.broke(hinge[0] - 0.5, hinge[1] - 0.3, hinge[2] - 0.5, wood, 6 + Math.round(size * 8));
    chunks.burst(Math.floor(hinge[0]), hinge[1], Math.floor(hinge[2]), wood, Math.round(between(CHUNKS.hinge)), {
      from: hinge,
      push: 3,
      scatter: 2,
    });

    if (leaves.kinds.length === 0) return;
    const shaken = Math.round(between(SHAKEN) + size * 6);
    const spots = Math.min(leaves.kinds.length, 6);
    for (let k = 0; k < spots; k++) {
      const n = leafAt(body);
      const [x, y, z] = placed(body, leaves.at, n);
      juice.shed(x - 0.5, y - 0.5, z - 0.5, leaves.kinds[n]!, Math.ceil(shaken / spots), { velocity: [0, 0.6, 0], scatter: 1.6 });
    }
  };

  /** The crown meets the ground or water at `struck` and starts crushing: a thud, and a splash in water */
  const shatter = (body: Body, struck: readonly number[], water: boolean) => {
    const { size } = body.plan;
    body.shattering = true;
    body.felling.thud(struck, 0.25 + size * 0.45);
    if (water) juice.motes.splash([struck[0]!, struck[1]!, struck[2]!], 10 + size * 10);
  };

  /**
   * The crushing wave sweeps the crown from where it struck to its far top: its leaves break loose
   * into blades billowing out and up from where each stood, with dust or splashes along the way,
   * and the crown's shade lifts as it goes
   */
  const crush = (body: Body, dt: number) => {
    if (!body.shattering || body.crownBreak >= CRUSH.end) return;
    const { leaves, size } = body.plan;
    body.crownBreak = Math.min(CRUSH.end, body.crownBreak + dt / CROWN_BREAK);
    body.crowned = body.crownBreak < CRUSH.bare;

    const o = body.slot * POSE;
    poseRows[o + 11] = body.crownBreak;
    poseRows[o + 13] = Math.min(1, body.crownBreak);

    const count = leaves.kinds.length;
    const from = body.leafBroken;
    while (body.leafBroken < count && leaves.keys[body.leafBroken]! <= body.crownBreak) body.leafBroken++;
    const broke = body.leafBroken - from;
    if (broke === 0) return;

    const blades = Math.min(BURST.most, Math.max(BURST.least, BURST.least + count * BURST.each + size * BURST.sized));
    body.owedLeaves += (blades * broke) / count;
    const [mx, , mz] = placed(body, body.crownMiddle, 0);
    const spots = Math.min(broke, BURST.spots, Math.floor(body.owedLeaves));
    for (let k = 0; k < spots; k++) {
      const n = from + Math.floor(((k + Math.random()) / spots) * broke);
      const point = placed(body, leaves.at, n);
      const [x, y, z] = point;
      const [ox, oz] = [x - mx, z - mz];
      const out = Math.max(0.5, Math.hypot(ox, oz));
      const drift = 1.2 + Math.random() * 1.2;
      const swept = sweptBy(body, point);
      const given = Math.floor(body.owedLeaves / (spots - k));
      body.owedLeaves -= given;
      juice.shed(x - 0.5, y - 0.5, z - 0.5, leaves.kinds[n]!, given, {
        velocity: [
          (ox / out) * drift + swept[0] * 0.3,
          1.5 + Math.random() * 1.7 + Math.max(0, swept[1]) * 0.2,
          (oz / out) * drift + swept[2] * 0.3,
        ],
        scatter: 1.6 + Math.random() * 0.8,
        size: between(BURST.size),
      });
    }

    const speed = Math.abs(body.spin) * body.plan.height * 0.6;
    for (; body.dusted < Math.round((body.dust * body.leafBroken) / count); body.dusted++) {
      const n = from + Math.floor(Math.random() * broke);
      strike(placed(body, leaves.at, n), 6 + speed * 0.3 + size * 4, leaves.kinds[n]!);
    }
  };

  /**
   * A hinge a blast left over air drops under gravity onto the ground under its trunk, as it tips,
   * drifting out from the blast as it flies; wood already lying on the ground props it up
   */
  const sink = (body: Body, dt: number) => {
    const { pivot, hinge, away, size, wood } = body.plan;
    // The ground under the trunk's middle, which a cut leaves as its stump's top
    const [hx, hz] = [hinge[0] + away[0] * body.drift, hinge[2] + away[1] * body.drift];
    const floor = ground.groundAt(Math.floor(hx), Math.floor(hz));
    if (body.dropVel === 0 && pivot[1] + body.drop <= floor + DROP.rest) return;

    const [drop, drift] = [body.drop, body.drift];
    body.dropVel += DROP.pull * dt;
    body.drop -= body.dropVel * dt;
    body.drift += body.driftVel * dt;
    if (pivot[1] + body.drop <= floor) {
      body.drop = Math.min(floor - pivot[1], drop);
      const speed = body.dropVel;
      if (speed > DROP.thuds) {
        const at = [hx, floor, hz] as const;
        body.felling.thud(at, Math.min(1, speed / 12) * (0.2 + size * 0.35));
        strike(at, 4 + speed * 0.6 + size * 4, wood);
      }
      body.dropVel = body.bounced || speed <= DROP.thuds ? 0 : -speed * DROP.bounce;
      body.bounced = true;
      body.driftVel = 0;
    }

    turn(body);
    if (body.angle < 0.25 || !meets(body, body.plan.reach.wood, DROP.propped)) return;
    [body.drop, body.drift, body.dropVel, body.driftVel] = [drop, drift, 0, 0];
    turn(body);
  };

  /** The trunk lands: a thud, dust along it and chunks where it struck */
  const land = (body: Body, struck: readonly number[]) => {
    const { woods, reach, size, wood } = body.plan;
    body.felling.thud(struck, 0.35 + size * 0.4);
    const speed = Math.abs(body.spin) * body.plan.height * 0.5;
    for (let k = 0; k < 4 && reach.wood.length > 0; k++) {
      const n = Math.floor(((k + 0.5) / 4) * (reach.wood.length / 3));
      strike(placed(body, reach.wood, n), 5 + speed * 0.4 + size * 4, woods.kinds[0] ?? wood);
    }
    chunks.burst(Math.floor(struck[0]!), Math.floor(struck[1]!), Math.floor(struck[2]!), wood, Math.round(between(CHUNKS.landing)), {
      push: 2.4,
      scatter: 2.2,
    });
  };

  /** Blades peeling off the crown's outside as it sweeps down, carried along with it */
  const rustle = (body: Body, dt: number) => {
    const { leaves } = body.plan;
    if (body.leafBroken >= leaves.kinds.length || body.angle < RUSTLE.from) return;
    body.owedBlades += RUSTLE.rate * body.spin * dt;
    for (let k = 0; k < RUSTLE.most && body.owedBlades >= 1; k++) {
      const count = Math.min(2, Math.floor(body.owedBlades));
      body.owedBlades -= count;
      const n = leafAt(body);
      const point = placed(body, leaves.at, n);
      const swept = sweptBy(body, point);
      juice.shed(point[0] - 0.5, point[1] - 0.5, point[2] - 0.5, leaves.kinds[n]!, count, {
        velocity: [swept[0] * 0.6, swept[1] * 0.6 + 0.3, swept[2] * 0.6],
        scatter: 1.2,
        size: 0.32,
      });
    }
  };

  /** Side branches that meet the ground or water snap off: their boxes hide, and they burst into chunks and splinters */
  const snap = (body: Body) => {
    const { branches, rows } = body.plan;
    for (const [k, branch] of branches.entries()) {
      if (body.snapped[k]) continue;
      let at: readonly number[] | undefined;
      for (const probe of branch.probes) {
        const [x, y, z] = placed(body, probe, 0);
        const floor = ground.groundAt(Math.floor(x), Math.floor(z));
        if (y - SNAP.lift <= floor || ground.waterAt(x, y - SNAP.lift, z) !== undefined) {
          at = [x, y, z];
          break;
        }
      }
      if (!at) continue;
      body.snapped[k] = 1;
      // Hidden in the plan's rows too, so packing the boxes down keeps it hidden
      new Uint32Array(rows.buffer)[branch.boxIndex * BOX + 13] = 0;
      root.device.queue.writeBuffer(root.unwrap(boxRows), (body.first + branch.boxIndex) * BOX * 4 + 52, ZERO_U32);
      const middle = placed(body, branch.center, 0);
      const swept = sweptBy(body, middle);
      const velocity = [swept[0] * SNAP.carried, swept[1] * SNAP.carried, swept[2] * SNAP.carried] as const;
      for (const point of [middle, at]) {
        chunks.burst(point[0]! - 0.5, point[1]! - 0.5, point[2]! - 0.5, branch.kind, Math.round(between(SNAP.chunks) / 2), {
          velocity,
          scatter: 1.6,
        });
      }
      juice.motes.broke(at[0]! - 0.5, at[1]! - 0.5, at[2]! - 0.5, branch.kind, 4 + Math.round(body.plan.size * 4));
      strike(at, 3 + Math.hypot(...swept) * 0.3, branch.kind);
      body.spin *= SNAP.kept;
    }
  };

  /** Turns a body by its spin, its crown crushing where it meets the ground or water and its wood bouncing and coming to lie */
  const fall = (body: Body, dt: number) => {
    const was = body.angle;
    body.spin += (TOPPLE.pull / body.lever) * Math.sin(Math.max(body.angle, TOPPLE.least)) * dt;
    // The crown catches the air, so the sweep stays stately rather than whipping down
    if (body.spin > 0) body.spin = Math.max(0, body.spin - (body.crowned ? DRAG.crowned : DRAG.bare) * body.spin * body.spin * dt);
    body.angle += body.spin * dt;
    if (body.angle >= TOPPLE.most) {
      body.angle = TOPPLE.most;
      body.spin = 0;
      body.phase = Phase.lying;
    }

    turn(body);
    if (body.angle >= SNAP.from) snap(body);
    if (!body.shattering && body.plan.leaves.kinds.length > 0) {
      const met = meets(body, body.plan.reach.leaves, 0.5);
      if (met) shatter(body, met.at, met.water !== undefined);
    }

    if (body.angle < 0.25 || body.spin <= 0) return;
    const met = meets(body, body.plan.reach.wood, 0.45);
    if (!met) return;
    // Back to where it touched, so it never sinks in
    body.angle = was;
    turn(body);
    if (!body.shattering) shatter(body, met.at, met.water !== undefined);
    if (body.landed++ === 0) land(body, met.at);
    if (body.spin > LANDING.still) body.spin *= -LANDING.kept;
    else {
      body.spin = 0;
      body.phase = Phase.lying;
    }
  };

  /** Breaks the lying wood up from its tip, throwing chunks and splinters as it goes */
  const breakUp = (body: Body, dt: number) => {
    const { woods, size } = body.plan;
    /** Whether wood `n` was a side branch that snapped on the way down */
    const gone = (n: number) => woods.branches[n]! >= 0 && body.snapped[woods.branches[n]!] === 1;

    body.splinter += dt / BREAKS;
    poseRows[body.slot * POSE + 12] = body.splinter;
    const total = woods.kinds.length;
    const thrown = Math.min(CHUNKS.most, Math.max(CHUNKS.least, CHUNKS.least - 2 + total * CHUNKS.each + size * CHUNKS.sized));
    let last = -1;
    for (; body.broken < total && woods.keys[body.broken]! < body.splinter; body.broken++) {
      if (gone(body.broken)) continue;
      last = body.broken;
      body.owedChunks += thrown / Math.max(1, total);
      const count = Math.floor(body.owedChunks);
      if (count === 0) continue;
      body.owedChunks -= count;
      const [x, y, z] = placed(body, woods.at, body.broken);
      chunks.burst(x - 0.5, y - 0.5, z - 0.5, woods.kinds[body.broken]!, count, { velocity: [0, 0.8, 0], scatter: 1.8 });
    }

    body.beat -= dt;
    if (last >= 0 && body.beat <= 0) {
      body.beat = SPLINTERS;
      const [x, y, z] = placed(body, woods.at, last);
      juice.motes.broke(x - 0.5, y - 0.5, z - 0.5, woods.kinds[last]!, 3 + Math.round(size * 3));
    }
    if (body.splinter >= 1.12) end(body);
  };

  return {
    /** The bark and wood chunks */
    renderer: chunks.renderer,
    /** The felled trees toppling, for the main pass and the sun's shadows */
    drawing,
    caster,

    get active() {
      return chunks.active || bodies.some((body) => body !== undefined);
    },
    /** Whether a felled tree is toppling or lying */
    get falling() {
      return bodies.some((body) => body !== undefined);
    },

    /** Where each felled tree's hinge is now, in world cells */
    get hinges() {
      return bodies.flatMap((body) => (body ? [[...placed(body, ORIGIN, 0)]] : []));
    },

    /** Whether any chunk or felled tree lies within `radius` of column `x, z` */
    near(x: number, z: number, radius: number) {
      for (const body of bodies) {
        if (!body) continue;
        const [px, , pz] = body.plan.pivot;
        if (Math.hypot(px - x, pz - z) < radius + body.plan.height) return true;
      }
      return chunks.near(x, z, radius);
    },

    burst: chunks.burst,

    /**
     * Starts `plan`'s tree toppling, on the frame its cells leave the volume, its sky copied
     * before the field fills without it. False when there is no room for it
     */
    fell(plan: Plan, felling: Felling) {
      const slot = bodies.findIndex((body) => body === undefined);
      if (slot < 0 || !room(plan.count)) return false;
      const [ax, az] = plan.away;
      const body: Body = {
        plan,
        felling,
        slot,
        first: top,
        axis: [az, -ax],
        lever: Math.max(2, plan.height * TOPPLE.lever),
        phase: Phase.falling,
        angle: 0,
        spin: between(TOPPLE.creak) + (felling.knocked ? TOPPLE.knocked : 0),
        age: 0,
        crowned: true,
        shattering: false,
        crownBreak: 0,
        leafBroken: 0,
        owedLeaves: 0,
        dusted: 0,
        dust: Math.round(between(BURST.dust)),
        crownMiddle: middleOf(plan.leaves.at),
        drop: 0,
        dropVel: 0,
        drift: 0,
        driftVel: felling.knocked ? DROP.drift : 0,
        bounced: false,
        landed: 0,
        lies: LIES,
        splinter: 0,
        broken: 0,
        owedChunks: 0,
        owedBlades: 0,
        beat: 0,
        snapped: new Uint8Array(plan.branches.length),
        still: true,
      };

      top += plan.count;
      bodies[slot] = body;
      upload(body);

      const o = slot * POSE;
      const origin = terrain.origins[0]!;
      const [vx, vz] = [origin.x + MARGIN, origin.y + MARGIN];
      const middle = [vx + VOLUME / 2, vz + VOLUME / 2];
      const fine =
        twigs() && Math.hypot(plan.tree.trunk[0] + 0.5 - middle[0]!, plan.tree.trunk[1] + 0.5 - middle[1]!) < TWIGS_FADE[1] + GROVE * 2;
      poseRows.set([...plan.pivot, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, fine ? 1 : 0, 0, vx, terrain.floor, vz, 0], o);

      pending |= 1 << slot;
      crack(body);
      return true;
    },

    /** Steps the chunks and the felled trees, before the frame draws them */
    update(dt: number) {
      chunks.update(dt);
      if (dt <= 0) return;
      for (const body of bodies) {
        if (!body) continue;
        if (body.felling.standing()) {
          end(body);
          continue;
        }
        if (body.still) {
          body.still = false;
          continue;
        }
        body.age += dt;
        if (body.phase === Phase.falling) {
          sink(body, dt);
          fall(body, dt);
          if (body.crowned) rustle(body, dt);
        } else if (body.phase === Phase.lying) {
          sink(body, dt);
          turn(body);
          // A crown that met nothing on the way down crushes where it lies
          if (!body.shattering) shatter(body, placed(body, body.crownMiddle, 0), false);
          if ((body.lies -= dt) <= 0) body.phase = Phase.breaking;
        } else breakUp(body, dt);
        crush(body, dt);
      }
    },

    /** Copies the sky of trees felled this frame, before the terrain fills its field without them, and uploads the poses */
    record(frame: Frame) {
      if (!bodies.some((body) => body !== undefined) && pending === 0) return;
      poses.buffer.write(poseRows.buffer);
      if (pending === 0) return;
      baking.write(pending);
      pending = 0;
      const pass = frame.encoder.beginComputePass({ label: 'felled tree skies' });
      bake.with(pass).dispatchWorkgroups(Math.ceil((SLOT * TREES) / 4), SHELTER / 4, SHELTER_LAYERS / 4);
      pass.end();
    },

    destroy() {
      chunks.destroy();
      boxRows.destroy();
      poses.buffer.destroy();
      baking.buffer.destroy();
      frozen.destroy();
    },
  };
}

export type Timber = ReturnType<typeof create>;
