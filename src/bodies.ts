import { instances, materials, meshPool, type lighting, type table } from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { d, std, type TgpuRoot } from 'typegpu';
import { quat, vec3 } from 'wgpu-matrix';
import type { Actor, Creatures } from './creatures.ts';

const AMBER = d.vec3f(1, 0.42, 0.09);
/**
 * The body's colours by `tone`: weathered warm stone, the moss that grows on its back, the pale
 * amber of its eyes, the paler stone of its head and the darker stone of its legs; then the seams
 * its core shows through. Light enough that its form reads on sunlit ground, darker than the turf.
 */
const TONES = [d.vec3f(0.25, 0.2, 0.16), d.vec3f(0.12, 0.2, 0.05), d.vec3f(0.75, 0.55, 0.22), d.vec3f(0.34, 0.29, 0.24), d.vec3f(0.14, 0.11, 0.09)];
const SEAM = d.vec3f(0.05, 0.035, 0.025);

/**
 * One block of a Cinderknoll's body. `tone` picks its colour; `ember` says how it shows the core:
 * 0 through a few cracks in its stone, above 0 over all of it, as its eyes and vents do.
 */
const Part = instances.define('Cinderknoll', {
  host: { glow: d.f32, ember: d.f32, tone: d.f32 },

  carry: (vertexIndex) => {
    'use gpu';
    return d.vec4f(meshPool.positionAt(vertexIndex), 0);
  },

  material: (_point, part, _base, carried) => {
    'use gpu';
    const local = carried.xyz;
    // A few cracks wander over the stone, wavering with height
    const along = local.x * 1.4 + local.z * 0.9 + std.sin(local.y * 9 + local.z * 3) * 0.18;
    const across = local.z * 1.2 - local.x * 0.7 + std.sin(local.y * 6 + 1.3) * 0.16;
    const crack = std.max(
      1 - std.smoothstep(0.025, 0.06, std.abs(std.fract(along) - 0.5)),
      1 - std.smoothstep(0.025, 0.06, std.abs(std.fract(across + 0.25) - 0.5)),
    ) * std.select(d.f32(0), d.f32(1), part.tone < 0.5);
    let base = TONES[0];
    if (part.tone > 0.5) base = TONES[1];
    if (part.tone > 1.5) base = TONES[2];
    if (part.tone > 2.5) base = TONES[3];
    if (part.tone > 3.5) base = TONES[4];
    const shows = std.select(crack, part.ember, part.ember > 0);
    const stone = materials.matte(std.mix(base, SEAM, crack));
    stone.emission = AMBER * (shows * part.glow * 0.8);
    return stone;
  },
});

type Triple = readonly [number, number, number];

/** A part's place on the body, its size, and where it turns from, in a body facing +x. */
interface Rig {
  size: Triple;
  /** The joint it hangs from, and where its centre lies from that joint. */
  joint: Triple;
  offset: Triple;
  ember: number;
  tone: number;
  /** Which limb it is, if any, and the way it scatters when the body crumbles. */
  limb?: 'head' | 'front' | 'back';
  scatter: Triple;
}

const LEG = 0.36;
/** The whole body's size against the rig's numbers. */
const SIZE = 1.2;
const NECK: Triple = [0.4, LEG + 0.42, 0];
const RIG: Rig[] = [
  // A squat stone torso with a mossy shell on its back and two cinder vents through it
  { size: [1, 0.56, 0.8], joint: [0, LEG, 0], offset: [0, 0.28, 0], ember: 0, tone: 0, scatter: [0, 0.4, 0] },
  { size: [0.84, 0.14, 0.7], joint: [0, LEG, 0], offset: [-0.05, 0.6, 0], ember: 0, tone: 1, scatter: [-0.2, 1, 0] },
  { size: [0.13, 0.16, 0.13], joint: [0, LEG, 0], offset: [-0.26, 0.72, 0.15], ember: 0.45, tone: 0, scatter: [-0.5, 1.2, 0.5] },
  { size: [0.11, 0.13, 0.11], joint: [0, LEG, 0], offset: [-0.06, 0.7, -0.17], ember: 0.45, tone: 0, scatter: [0.2, 1.2, -0.5] },
  // A blunt head of paler stone held out on a short neck, a heavy jaw, two eyes
  { size: [0.5, 0.4, 0.5], joint: NECK, offset: [0.32, 0.08, 0], ember: 0, tone: 3, limb: 'head', scatter: [1, 0.6, 0] },
  { size: [0.36, 0.12, 0.42], joint: NECK, offset: [0.4, -0.17, 0], ember: 0, tone: 3, limb: 'head', scatter: [1, 0.1, 0] },
  { size: [0.08, 0.12, 0.12], joint: NECK, offset: [0.59, 0.13, 0.13], ember: 1.4, tone: 2, limb: 'head', scatter: [1, 0.8, 0.6] },
  { size: [0.08, 0.12, 0.12], joint: NECK, offset: [0.59, 0.13, -0.13], ember: 1.4, tone: 2, limb: 'head', scatter: [1, 0.8, -0.6] },
  // A mossy hump over the shoulders and a stub of a tail, so it reads end to end
  { size: [0.4, 0.16, 0.52], joint: [0, LEG, 0], offset: [0.18, 0.68, 0], ember: 0, tone: 1, scatter: [0.3, 1.1, 0] },
  { size: [0.3, 0.2, 0.26], joint: [0, LEG, 0], offset: [-0.6, 0.16, 0], ember: 0, tone: 0, scatter: [-1, 0.3, 0] },
  // Four stubby legs of darker stone, set out past the torso
  { size: [0.26, LEG + 0.04, 0.26], joint: [0.3, LEG, 0.34], offset: [0, -LEG / 2, 0], ember: 0, tone: 4, limb: 'front', scatter: [0.6, -0.2, 1] },
  { size: [0.26, LEG + 0.04, 0.26], joint: [0.3, LEG, -0.34], offset: [0, -LEG / 2, 0], ember: 0, tone: 4, limb: 'front', scatter: [0.6, -0.2, -1] },
  { size: [0.26, LEG + 0.04, 0.26], joint: [-0.3, LEG, 0.34], offset: [0, -LEG / 2, 0], ember: 0, tone: 4, limb: 'back', scatter: [-0.6, -0.2, 1] },
  { size: [0.26, LEG + 0.04, 0.26], joint: [-0.3, LEG, -0.34], offset: [0, -LEG / 2, 0], ember: 0, tone: 4, limb: 'back', scatter: [-0.6, -0.2, -1] },
];

const UP: Triple = [0, 1, 0];
const SIDE: Triple = [0, 0, 1];

/** How a Cinderknoll's glow breathes: by how much, how many times a second, and its core light's reach and strength to its glow. */
const BREATH = { depth: 0.3, rate: 0.28, reach: 9, light: 1.3 };

/**
 * Creates the Cinderknolls' bodies: fourteen blocks for each, posed every frame from what its actor
 * does, and a point light at its core that follows its glow.
 */
export function create(
  root: TgpuRoot,
  creatures: Creatures,
  lamps: table.Table<typeof lighting.PointLight>,
) {
  const shape = meshes.box();
  const pool = meshPool.create(root, meshPool.roomFor([shape]));
  const cube = pool.add(shape);
  const count = creatures.actors.length;
  const set = instances.create(root, pool, { kind: Part, capacity: count * RIG.length });
  const parts = creatures.actors.map(() => RIG.map((rig) => set.add(cube, { scale: 0, ember: rig.ember, tone: rig.tone })));
  const cores = creatures.actors.map(() => lamps.add({ color: [1, 0.42, 0.09], intensity: 0, range: BREATH.reach }));
  let clock = 0;

  const turn = quat.create();
  const local = quat.create();
  const spin = quat.create();
  const point = vec3.create();
  const scale = vec3.create();

  /** Places each of an actor's parts: the body squashes and swells, the legs swing, the head looks. */
  function pose(actor: Actor, i: number, glow: number) {
    const swell = 1 + actor.swell;
    const squash = 1 + actor.stretch * 0.35;
    const widen = 1 - actor.stretch * 0.15;
    const crumble = actor.crumble;
    const shake = actor.shake;
    const jitter = [Math.sin(clock * 53 + i) * shake, 0, Math.cos(clock * 47 + i * 2) * shake];
    // A body digging in or out leans and sinks as one
    const sink = actor.sunk * 1.15;
    quat.fromAxisAngle(UP, -actor.heading, turn);
    quat.rotateZ(turn, actor.sunk * 0.5, turn);
    // It rolls onto each pair of legs in turn as it waddles
    quat.rotateX(turn, Math.sin(actor.stride * Math.PI) * 0.07 * actor.swing, turn);

    RIG.forEach((rig, n) => {
      quat.identity(local);
      let lift = 0;
      if (rig.limb === 'head') {
        quat.rotateY(local, actor.look, local);
        quat.rotateZ(local, actor.nod, local);
      } else if (rig.limb) {
        // Legs step in diagonal pairs, each lifting as it swings forward
        const phase = actor.stride * Math.PI + ((rig.limb === 'front') === rig.joint[2] > 0 ? 0 : Math.PI);
        quat.rotateZ(local, Math.sin(phase) * 0.55 * actor.swing, local);
        lift = Math.max(0, Math.cos(phase)) * 0.07 * actor.swing;
      }
      // The joint, then the part hung from it, squashed with the body
      vec3.transformQuat(rig.offset, local, point);
      vec3.add(point, rig.joint, point);
      point[1] = (point[1]! + lift) * (rig.limb === 'front' || rig.limb === 'back' ? 1 : squash);
      vec3.mulScalar(point, swell * SIZE, point);
      if (crumble > 0) {
        vec3.addScaled(point, rig.scatter, crumble * 0.7, point);
        point[1] -= crumble * crumble * 0.9;
        quat.fromAxisAngle(SIDE, crumble * (n % 2 ? 2.3 : -1.9), spin);
        quat.multiply(local, spin, local);
      }
      vec3.transformQuat(point, turn, point);
      point[0] += actor.x + jitter[0]!;
      point[1] += actor.y - sink;
      point[2] += actor.z + jitter[2]!;

      const shrink = (1 - crumble * 0.55) * swell * SIZE;
      vec3.set(rig.size[0]! * widen * shrink, rig.size[1]! * (rig.limb ? 1 : squash) * shrink, rig.size[2]! * widen * shrink, scale);
      if (rig.limb === 'front' || rig.limb === 'back') vec3.set(rig.size[0]! * shrink, rig.size[1]! * shrink, rig.size[2]! * shrink, scale);
      set.write(parts[i]![n]!, {
        position: point,
        rotation: quat.multiply(turn, local),
        scale: creatures.shown(i) ? scale : 0,
        glow,
      });
    });
  }

  return {
    renderer: set.renderer(),

    /** Poses each body and moves its light to its core, before the frame's passes. */
    update(dt: number) {
      clock += dt;
      creatures.actors.forEach((actor, i) => {
        const breath = 1 + BREATH.depth * Math.sin((clock * BREATH.rate + i * 0.37) * Math.PI * 2);
        const glow = creatures.shown(i) ? creatures.glow(i) * breath : 0;
        pose(actor, i, glow);
        lamps.fields.position.set(cores[i]!, actor.x, actor.y + 0.6 - actor.sunk, actor.z);
        lamps.fields.intensity.set(cores[i]!, glow > 0.1 ? glow * BREATH.light : 0);
      });
      set.flush();
    },

    destroy() {
      set.destroy();
      pool.destroy();
    },
  };
}
