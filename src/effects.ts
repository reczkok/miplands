import { cameras, clock, particles, shading, type Frame } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, type TgpuRoot } from 'typegpu';
import { COLORS } from './land.ts';

/** Fireflies born a second at night, each living about `LIFE` seconds. */
const SWARM = 16;
const LIFE = 7;
/** Lamps whose warm air shows as rising motes, and the motes each sheds a second. */
const WARMED = 16;
const MOTES = 5;
/** Wind streaks a second, per cell a second of speed past `STREAKING`. */
const STREAKING = 16;
const GUSTS = 7;

/** A thin streak along a particle's velocity, as long as a fifth of a second of it. */
const streak = (particle: particles.Particle, corner: d.v2f) => {
  'use gpu';
  const along = particle.velocity * 0.2;
  const across = std.cross(particle.velocity, cameras.forwardOf(cameras.current.$));
  const side = across * ((particle.size * 0.5) / std.max(std.length(across), 1e-4));
  return particle.position + along * corner.y + side * corner.x;
};

/** Faint air, brightest along a streak's middle. */
const air = (particle: particles.Particle, local: d.v2f) => {
  'use gpu';
  const life = std.sin((particle.age / particle.life) * 3.1416);
  const edge = (1 - local.x * local.x) * (1 - local.y * local.y);
  return d.vec4f(particle.color.xyz * (edge * life * particle.color.w), 0);
};

/** A square chip of a block, lit as the block was. */
const chip = (particle: particles.Particle, _local: d.v2f) => {
  'use gpu';
  return d.vec4f(particle.color.xyz * shading.incoming(particle.position) * 0.3, 1);
};

/** A point of light that swells and fades over its life, pulsing. */
const glint = (particle: particles.Particle, local: d.v2f) => {
  'use gpu';
  const life = std.sin((particle.age / particle.life) * 3.1416);
  const pulse = 0.55 + 0.45 * std.sin(particle.age * 4 + particle.seed * 40);
  return particles.glowingDisc(particle, local) * (life * pulse);
};

/** A puff of dust, lit by the light where it hangs. */
const puff = (particle: particles.Particle, local: d.v2f) => {
  'use gpu';
  const disc = particles.softDisc(particle, local);
  return d.vec4f(disc.xyz * shading.incoming(particle.position) * 0.3, disc.w * 0.8);
};

/** Glints wander: a slow noise turns each one's course. */
const wander = (particle: particles.Particle, dt: number, _slot: number) => {
  'use gpu';
  const next = particles.Particle(particle);
  const at = particle.position.xz * 0.3 + particle.seed * 31;
  const turn = d.vec3f(
    perlin2d.sample(at + particle.age * 0.25),
    perlin2d.sample(at.yx + 7.7) * 0.35,
    perlin2d.sample(at + 19.3 - particle.age * 0.25),
  );
  next.velocity = particle.velocity + turn * (dt * 2.4);
  return next;
};

/**
 * Creates the small moving things: chips that fly from a dug block, sparks from a Cinderknoll,
 * and fireflies around the player at night.
 */
export function create(root: TgpuRoot, view: cameras.CustomCamera) {
  const sim = clock.fixedStep({ step: 1 / 60 });
  const chips = particles.create(root, view, {
    label: 'chips',
    capacity: 512,
    step: sim.step,
    blend: 'over',
    shade: chip,
    settings: { gravity: [0, -17, 0], drag: 0.5 },
  });
  const glints = particles.create(root, view, {
    label: 'glints',
    capacity: 1024,
    step: sim.step,
    update: wander,
    shade: glint,
    settings: { gravity: [0, 0, 0], drag: 1.6 },
  });
  const dust = particles.create(root, view, {
    label: 'dust',
    capacity: 1024,
    step: sim.step,
    blend: 'over',
    shade: puff,
    settings: { gravity: [0, 0.6, 0], drag: 1.4 },
  });
  // The rush of air past the eye at speed is an overlay on the finished picture, never hidden
  const winds = particles.create(root, view, {
    label: 'wind',
    capacity: 512,
    step: sim.step,
    place: streak,
    shade: air,
    settings: { gravity: [0, 0, 0], drag: 0 },
  });
  const gustAt: [number, number, number] = [0, 0, 0];
  const gustSpeed: [number, number, number] = [0, 0, 0];
  const gusts = winds.stream(0, {
    position: gustAt,
    area: [9, 6, 9],
    velocity: gustSpeed,
    color: [0.4, 0.43, 0.46, 1],
    size: 0.05,
    life: 0.5,
  });
  // Warm air over lamps: motes that drift up out of each
  const warmth = Array.from({ length: WARMED }, () => {
    const at: [number, number, number] = [0, 0, 0];
    const motes = glints.stream(0, {
      position: at,
      area: [1.6, 0.4, 1.6],
      velocity: [0, 5.5, 0],
      scatter: 0.6,
      color: [2.4, 0.9, 0.25, 1],
      size: 0.07,
      life: 3,
    });
    return { at, motes };
  });
  // A caught wisp's surge leaves a wake of cold light that streams past the eye
  const wakeAt: [number, number, number] = [0, 0, 0];
  const wakeSpeed: [number, number, number] = [0, 0, 0];
  const wake = winds.stream(0, {
    position: wakeAt,
    area: [2.2, 1.4, 2.2],
    velocity: wakeSpeed,
    scatter: 1.2,
    color: [0.22, 0.36, 0.5, 1],
    size: 0.06,
    life: 0.45,
  });
  const around: [number, number, number] = [0, 0, 0];
  const flies = glints.stream(0, {
    position: around,
    area: [20, 2.2, 20],
    scatter: 0.3,
    color: [1.6, 2.4, 0.5, 1],
    size: 0.11,
    life: LIFE,
  });

  return {
    /** What the world hides: chips, dust, sparks, motes and fireflies. */
    drawings: [chips.drawing, dust.drawing, glints.drawing],
    /** The air rushing past the eye, drawn over the finished picture. */
    overlay: winds.drawing,

    /** Shows warm air rising over these lamp cells, up to `WARMED` of them. */
    warm(cells: readonly (readonly [number, number, number])[]) {
      warmth.forEach(({ at, motes }, n) => {
        const cell = cells[n];
        motes.rate = cell ? MOTES : 0;
        if (cell) at.splice(0, 3, cell[0] + 0.5, cell[1] + 1.4, cell[2] + 0.5);
      });
    },

    /**
     * Blows streaks of wind past an eye moving at `velocity`, ahead of it along its course, once
     * it is fast enough to feel the air.
     */
    wind(eye: readonly number[], velocity: readonly number[]) {
      const speed = Math.hypot(...velocity);
      gusts.rate = Math.max(0, speed - STREAKING) * GUSTS;
      const ahead = 0.3;
      for (let axis = 0; axis < 3; axis++) {
        gustAt[axis] = eye[axis]! + velocity[axis]! * ahead;
        gustSpeed[axis] = -velocity[axis]! * 0.2;
      }
    },

    /**
     * A wisp caught by a body moving along `course`: a flash of cold light where it was, and a rush
     * of air past the eye.
     */
    caught(at: readonly number[], eye: readonly number[], course: readonly number[]) {
      glints.burst({
        count: 140,
        position: [at[0]!, at[1]!, at[2]!],
        scatter: 11,
        color: [1.2, 2.2, 3.2, 1],
        size: 0.22,
        life: 0.9,
      });
      const speed = Math.max(Math.hypot(...course), 1);
      const along = course.map((v) => (v / speed) * 50);
      winds.burst({
        count: 80,
        position: [eye[0]! + along[0]! * 0.25, eye[1]! + along[1]! * 0.25, eye[2]! + along[2]! * 0.25],
        area: [7, 5, 7],
        velocity: [-along[0]!, -along[1]!, -along[2]!],
        scatter: 4,
        color: [0.45, 0.5, 0.55, 1],
        size: 0.05,
        life: 0.4,
      });
    },

    /**
     * Streams cold light past an eye moving at `velocity`, while `surge` is left of a caught wisp's
     * boost: the motes start just ahead and fall behind it.
     */
    trail(eye: readonly number[], velocity: readonly number[], surge: number) {
      wake.rate = surge > 0.05 ? surge * 120 : 0;
      for (let axis = 0; axis < 3; axis++) {
        wakeAt[axis] = eye[axis]! + velocity[axis]! * 0.12;
        wakeSpeed[axis] = velocity[axis]! * 0.3;
      }
    },

    /** Throws chips of a kind from the cell it was dug out of. */
    chip(x: number, y: number, z: number, kind: number) {
      const color = COLORS[kind]!;
      chips.burst({
        count: 16,
        position: [x + 0.5, y + 0.5, z + 0.5],
        area: [0.35, 0.35, 0.35],
        velocity: [0, 2.6, 0],
        scatter: 2.4,
        color: [color.x, color.y, color.z, 1],
        size: 0.13,
        life: 0.75,
      });
    },

    /**
     * A blast at a point: chips of the cells it took flung out in their colours, a cloud of dust
     * as wide as it, and a burst of sparks.
     */
    blast(at: readonly number[], radius: number, kinds: readonly number[]) {
      const position: [number, number, number] = [at[0]!, at[1]!, at[2]!];
      for (const kind of kinds) {
        const color = COLORS[kind]!;
        chips.burst({ count: 24, position, area: [radius * 0.4, radius * 0.3, radius * 0.4], velocity: [0, 9, 0], scatter: 13, color: [color.x, color.y, color.z, 1], size: 0.2, life: 2.2 });
      }
      dust.burst({ count: 90, position, area: [radius * 0.7, radius * 0.4, radius * 0.7], velocity: [0, 2.5, 0], scatter: 5, color: [0.55, 0.5, 0.44, 1], size: radius * 0.55, life: 4.5 });
      glints.burst({ count: 160, position, scatter: 16, color: [6, 2.4, 0.5, 1], size: 0.25, life: 0.9 });
    },

    /** Steam off water that lava meets at a point: pale puffs that rise and spread. */
    steam(at: readonly number[]) {
      dust.burst({ count: 6, position: [at[0]!, at[1]!, at[2]!], area: [0.5, 0.2, 0.5], velocity: [0, 3.5, 0], scatter: 1.2, color: [0.85, 0.87, 0.9, 0.55], size: 1.4, life: 3 });
    },

    /** A fuse burning at a point: a spark or two a frame. */
    fizz(at: readonly number[]) {
      glints.burst({ count: 2, position: [at[0]!, at[1]! + 0.15, at[2]!], scatter: 2.5, color: [5, 2.2, 0.5, 1], size: 0.09, life: 0.3 });
    },

    /** Scatters sparks from a point: many for a burst, a few for a pop. */
    spark(x: number, y: number, z: number, burst: boolean) {
      glints.burst({
        count: burst ? 110 : 24,
        position: [x, y, z],
        scatter: burst ? 9 : 4,
        color: [5, 1.9, 0.35, 1],
        size: burst ? 0.3 : 0.18,
        life: burst ? 1.1 : 0.6,
      });
    },

    /** Steps the particles by the frame's time, with fireflies around a point while it is night. */
    record(frame: Frame, at: readonly number[], night: boolean) {
      around.splice(0, 3, at[0]!, at[1]! + 1.8, at[2]!);
      flies.rate = night ? SWARM : 0;
      const pass = frame.encoder.beginComputePass();
      const systems = [chips, dust, glints, winds];
      for (const system of systems) system.spawn(pass);
      for (let steps = sim.advance(frame.dt); steps > 0; steps--) {
        for (const system of systems) system.step(pass);
      }
      for (const system of systems) system.compact(pass, sim.ahead);
      pass.end();
    },

    initAsync: () => Promise.all([chips, dust, glints, winds].map((system) => system.initAsync())),

    destroy() {
      for (const system of [chips, dust, glints, winds]) system.destroy();
    },
  };
}
