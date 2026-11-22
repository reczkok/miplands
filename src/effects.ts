import { cameras, clock, environment, particles, shading, type Frame } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, type TgpuRoot } from 'typegpu';
import { COLORS } from './land.ts';
import * as plumeOf from './plume.ts';

/** Fireflies born a second at night, each living about `LIFE` seconds. */
const SWARM = 16;
const LIFE = 7;
/** Lamps whose warm air shows as rising motes, and the motes each sheds a second. */
const WARMED = 16;
/** The monuments' thermals that show motes at once. */
const COLUMNS = 8;
const MOTES = 5;
/** Wind streaks a second, per cell a second of speed past `STREAKING`. */
const STREAKING = 16;
const GUSTS = 7;
/** The box ahead of the eye the streaks start in. */
const GUSTED = [9, 6, 9] as const;

/**
 * A streak's half width as seen from its distance, in radians: about half a pixel to two of a
 * picture 1,440 tall. Within `NEARING` cells of the eye it fades out, before the near plane cuts it.
 */
const THIN = 0.0004;
const THICK = 0.0016;
const NEARING = [0.6, 2.5] as const;

/**
 * A thin streak along a particle's velocity, as long as a fifth of a second of it: a ribbon
 * turned about its line to face the eye, `size` wide within `THIN` and `THICK`.
 */
const streak = (particle: particles.Particle, corner: d.v2f) => {
  'use gpu';
  const along = particle.velocity * 0.2;
  const ray = particle.position - cameras.current.$.position;
  const away = std.length(ray);
  const across = std.cross(particle.velocity, ray);
  const half = std.clamp(particle.size * 0.5, away * THIN, away * THICK);
  const side = across * (half / std.max(std.length(across), 1e-6));
  return particle.position + along * corner.y + side * corner.x;
};

/** Faint air, brightest along a streak's middle, fading out as it nears the eye. */
const air = (particle: particles.Particle, local: d.v2f) => {
  'use gpu';
  const life = std.sin((particle.age / particle.life) * 3.1416);
  const edge = (1 - local.x * local.x) * (1 - local.y * local.y);
  const near = std.smoothstep(NEARING[0], NEARING[1], std.distance(particle.position, cameras.current.$.position));
  return d.vec4f(particle.color.xyz * (edge * life * near * particle.color.w), 0);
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

/** Vapour swells as it rises, to this many times its size by the end of its life. */
const SWELLS = 3.5;

/** A corner of a camera-facing puff that swells with age. */
const billow = (particle: particles.Particle, corner: d.v2f) => {
  'use gpu';
  const grown = particles.Particle(particle);
  grown.size = particle.size * (1 + ((SWELLS - 1) * particle.age) / particle.life);
  return particles.facing(grown, corner);
};

/** A puff of vapour, pale and lit by the sun where it hangs and the sky, thinning as it swells. */
const vapour = (particle: particles.Particle, local: d.v2f) => {
  'use gpu';
  const disc = particles.softDisc(particle, local);
  const thins = 1 - (0.6 * particle.age) / particle.life;
  const light = shading.incoming(particle.position) * 0.35 + environment.irradiance(d.vec3f(0, 1, 0)) * 0.6;
  return d.vec4f(disc.xyz * light, disc.w * thins);
};

/**
 * A puff of chimney smoke: grey, lit by the sky, thinning as it swells. It takes the sun only
 * while the sun is up, as the day keeps its sunlight on until it is well under the horizon, and a
 * lamp's light, such as the hearth's, only in its first two cells of rise, where it leaves a pool
 * of light, so smoke over a town at night stays grey.
 */
const smoky = (particle: particles.Particle, local: d.v2f) => {
  'use gpu';
  const disc = particles.softDisc(particle, local);
  const age = particle.age / particle.life;
  const air = shading.settings();
  const point = shading.Point();
  point.position = d.vec3f(particle.position);
  const sun = air.sunColor * (air.sunIntensity * shading.sunShare(point));
  const sky = (air.skyTop + air.skyBottom) * (0.5 * air.skyIntensity);
  const lamps = shading.incoming(particle.position) - sun - sky;
  const risen = std.saturate(shading.towardsSun().y * 10);
  const low = 1 - std.smoothstep(1.2, 2.4, particle.age);
  const light = (sky + sun * risen + lamps * (0.4 * low)) * 0.3 + environment.irradiance(d.vec3f(0, 1, 0)) * 0.7;
  return d.vec4f(disc.xyz * light, disc.w * (1 - 0.75 * age));
};

/** A big charge's body: a dark iron ball, lit as it falls. */
const iron = (particle: particles.Particle, local: d.v2f) => {
  'use gpu';
  const across = std.dot(local, local);
  const round = std.sqrt(std.max(1 - across, 0));
  const inside = std.select(d.f32(0), d.f32(1), across < 1);
  const light = shading.incoming(particle.position) * (0.1 + 0.25 * round) + environment.irradiance(d.vec3f(0, 1, 0)) * 0.08;
  return d.vec4f(particle.color.xyz * light * inside, inside);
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
 * Creates the small moving things: chips that fly from a dug block, sparks,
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
  const vapours = particles.create(root, view, {
    label: 'vapour',
    capacity: 2048,
    step: sim.step,
    blend: 'over',
    place: billow,
    shade: vapour,
    settings: { gravity: [0, 1.2, 0], drag: 0.9 },
  });
  const smokes = particles.create(root, view, {
    label: 'smoke',
    capacity: 2048,
    step: sim.step,
    blend: 'over',
    place: billow,
    shade: smoky,
    settings: { gravity: [0, 0.5, 0], drag: 0.6 },
  });
  // A big charge's body as it falls, its plume and the ring of dust its blast drives out, recorded
  // only while one is about
  const shells = particles.create(root, view, {
    label: 'shells',
    capacity: 16,
    step: sim.step,
    blend: 'over',
    shade: iron,
    settings: { gravity: [0, 0, 0], drag: 0 },
  });
  const plumes = plumeOf.create(root, view);
  /** The seconds the effects have run, and until when a big charge's are about. */
  let clockTime = 0;
  let heavyUntil = -1;
  // The rush of air past the eye at speed is an overlay on the finished picture, never hidden
  const winds = particles.create(root, view, {
    label: 'wind',
    capacity: 512,
    step: sim.step,
    place: streak,
    shade: air,
    settings: { gravity: [0, 0, 0], drag: 0 },
  });
  const ordinary = [chips, dust, vapours, smokes, glints, winds];
  const withShells = [...ordinary, shells];
  const owned = [plumes, ...withShells];
  const gustAt: [number, number, number] = [0, 0, 0];
  const gustSpeed: [number, number, number] = [0, 0, 0];
  const gusts = winds.stream(0, {
    position: gustAt,
    area: GUSTED,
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
  // Thermals over the monuments of `?light`: motes rising through each column
  const columns = Array.from({ length: COLUMNS }, () => {
    const at: [number, number, number] = [0, 0, 0];
    const motes = glints.stream(0, { position: at, area: [18, 150, 18], velocity: [0, 16, 0], scatter: 1, color: [2.6, 1.7, 0.7, 1], size: 0.35, life: 3 });
    return { at, motes };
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
    drawings: [chips.drawing, dust.drawing, vapours.drawing, smokes.drawing, glints.drawing],
    /** A big charge's body, plume and ring of dust, while `heavy` says they are about. */
    heavyDrawings: [shells.drawing, plumes.cores, plumes.drawing] as const,
    get heavy() {
      return clockTime <= heavyUntil;
    },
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
     * it is fast enough to feel the air, all over the land as `landAt` gives its height there: the
     * streaks draw over the finished picture, so one in the land would show on it.
     */
    wind(eye: readonly number[], velocity: readonly number[], landAt: (x: number, z: number) => number | undefined) {
      const speed = Math.hypot(velocity[0]!, velocity[1]!, velocity[2]!);
      gusts.rate = Math.max(0, speed - STREAKING) * GUSTS;
      const ahead = 0.3;
      for (let axis = 0; axis < 3; axis++) {
        gustAt[axis] = eye[axis]! + velocity[axis]! * ahead;
        gustSpeed[axis] = -velocity[axis]! * 0.2;
      }
      if (gusts.rate > 0) gustAt[1] = Math.max(gustAt[1], (landAt(gustAt[0], gustAt[2]) ?? -Infinity) + GUSTED[1] / 2);
    },

    /**
     * A wisp caught by a body moving along `course`: a flash of cold light where it was, `bright`
     * as strong, and a rush of air past the eye.
     */
    caught(at: readonly number[], eye: readonly number[], course: readonly number[], bright = 1) {
      glints.burst({
        count: Math.round(140 * bright),
        position: [at[0]!, at[1]!, at[2]!],
        scatter: 11,
        color: [1.2 * bright, 2.2 * bright, 3.2 * bright, 1],
        size: 0.22,
        life: 0.9,
      });
      const speed = Math.max(Math.hypot(...course), 1);
      const along = course.map((v) => (v / speed) * 50);
      winds.burst({
        count: 30,
        position: [eye[0]! + along[0]! * 0.25, eye[1]! + along[1]! * 0.25, eye[2]! + along[2]! * 0.25],
        area: [7, 5, 7],
        velocity: [-along[0]!, -along[1]!, -along[2]!],
        scatter: 4,
        color: [0.45, 0.5, 0.55, 1],
        size: 0.05,
        life: 0.4,
      });
    },

    /** Sends motes up thermal `n`'s column round a point, so many a second. */
    column(n: number, at: readonly number[], rate: number) {
      const column = columns[n];
      if (!column) return;
      column.motes.rate = rate;
      column.at.splice(0, 3, at[0]!, at[1]!, at[2]!);
    },

    /** A burst of glowing sparks at a point. */
    burst(at: readonly number[], options: { count: number; scatter: number; color: [number, number, number, number]; size: number; life: number }) {
      glints.burst({ ...options, position: [at[0]!, at[1]!, at[2]!] });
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

    /** Steam off water that lava meets at a point: pale puffs that boil up and swell into a plume. */
    steam(at: readonly number[]) {
      vapours.burst({ count: 5, position: [at[0]!, at[1]!, at[2]!], area: [0.6, 0.2, 0.6], velocity: [0, 4.5, 0], scatter: 1.6, color: [0.9, 0.92, 0.95, 0.55], size: 1.3, life: 4 });
    },

    /** A puff of a chimney's or a hearth's smoke at a point, drifting downwind as `drift` says: a thin grey thread over time. */
    smoke(at: readonly number[], drift: readonly number[]) {
      smokes.burst({ count: 1, position: [at[0]!, at[1]!, at[2]!], area: [0.2, 0.1, 0.2], velocity: [drift[0]!, 0.7, drift[1]!], scatter: 0.25, color: [0.36, 0.35, 0.34, 0.6], size: 0.75, life: 12 });
    },

    /** Spray where a fall lands at a point, as thick as `strength` from 0 to 1: a puff of mist that drifts up and spreads. */
    spray(at: readonly number[], strength: number) {
      vapours.burst({ count: 1, position: [at[0]!, at[1]! + 0.3, at[2]!], area: [0.5, 0.2, 0.5], velocity: [0, 1.2, 0], scatter: 2.2, color: [0.85, 0.9, 0.92, 0.18 + 0.22 * strength], size: 0.6 + 0.6 * strength, life: 2.4 });
    },

    /** A fuse burning at a point: a spark or two a frame, or a bright spray of them on a big charge. */
    fizz(at: readonly number[], big = false) {
      if (big) glints.burst({ count: 6, position: [at[0]!, at[1]! + 0.6, at[2]!], scatter: 5, color: [14, 6, 1.4, 1], size: 0.32, life: 0.45 });
      else glints.burst({ count: 2, position: [at[0]!, at[1]! + 0.15, at[2]!], scatter: 2.5, color: [5, 2.2, 0.5, 1], size: 0.09, life: 0.3 });
    },

    /** A big charge's body at a point, moving at a velocity, for a frame. */
    shell(at: readonly number[], velocity: readonly number[]) {
      heavyUntil = Math.max(heavyUntil, clockTime + 0.5);
      shells.burst({ count: 1, position: [at[0]!, at[1]!, at[2]!], velocity: [velocity[0]!, velocity[1]!, velocity[2]!], color: [0.16, 0.15, 0.14, 1], size: 1.3, life: 0.017, variance: 0 });
    },

    /**
     * The fireball and mushroom of a big charge's burst at a point, of its blast's `scale`, and its
     * ring of dust, as wide as its crater's `radius`, over land whose height `heightAt` gives.
     */
    plume(at: readonly number[], scale: number, radius: number, heightAt: (x: number, z: number) => number | undefined) {
      heavyUntil = Math.max(heavyUntil, clockTime + plumeOf.lastsOf(scale) + 1);
      plumes.burst(at, scale, radius, heightAt);
    },

    /** Steps the particles by the frame's time, with fireflies around a point while it is night. */
    record(frame: Frame, at: readonly number[], night: boolean) {
      around.splice(0, 3, at[0]!, at[1]! + 1.8, at[2]!);
      flies.rate = night ? SWARM : 0;
      clockTime += frame.dt;
      const pass = frame.encoder.beginComputePass();
      const systems = clockTime <= heavyUntil ? withShells : ordinary;
      for (const system of systems) system.spawn(pass);
      for (let steps = sim.advance(frame.dt); steps > 0; steps--) {
        for (const system of systems) system.step(pass);
      }
      for (const system of systems) system.compact(pass, sim.ahead);
      pass.end();
      plumes.record(frame);
    },

    initAsync: () => Promise.all(owned.map((system) => system.initAsync())),

    destroy() {
      for (const system of owned) system.destroy();
    },
  };
}

export type Effects = ReturnType<typeof create>;
