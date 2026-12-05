import { cameras, clock, environment, particles, pipelines, shading, type Frame } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, type TgpuRoot } from 'typegpu';
import type { Boxes } from '../render/boxes.ts';
import { COLORS } from '../world/land.ts';
import * as mushroomOf from './mushroom.ts';
import * as plumeOf from './plume.ts';
import { row } from '../app/rows.ts';
import * as smokeOf from './smoke.ts';

/** Fireflies born a second at night, each living about `LIFE` seconds. */
const SWARM = 16;
const LIFE = 7;
/** Lamps whose warm air shows as rising motes, and the motes each sheds a second. */
const WARMED = 16;
const MOTES = 5;
const MOTE_LIFE = 3;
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

/**
 * A puff of dust, lit by the light where it hangs, as at its middle: `smoke.sorted` lights it once
 * and fades it towards its edge as `particles.softDisc` does, thinning over its life.
 */
const puff = (particle: particles.Particle) => {
  'use gpu';
  const strength = particle.color.w * (1 - particle.age / particle.life);
  return d.vec4f(particle.color.xyz * shading.incoming(particle.position) * (strength * 0.3), strength * 0.8);
};

/**
 * The simulated time a burst of particles `life` seconds long, `variance` of it either way, made
 * by now, has aged out by: a step on, for the steps' rounding.
 */
export const outlived = (sim: clock.FixedStep, life: number, variance = 0.25) => sim.time + life * (1 + variance) + sim.step;

/** The seconds a blast's dust hangs. */
const DUST_LIFE = 4.5;
/** The seconds the rush of air past the eye lasts, a caught wisp's burst of it and its wake's motes. */
const WIND_LIFE = 0.4;
const WAKE_LIFE = 0.45;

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
export function create(root: TgpuRoot, view: cameras.CustomCamera, boxes: Boxes) {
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
  // Drawn only far to near, through `dusts`
  const dust = particles.create(root, view, {
    label: 'dust',
    capacity: 1024,
    step: sim.step,
    settings: { gravity: [0, 0.6, 0], drag: 1.4 },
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
  /** What blasts and big charges add, which `later` compiles after the first frames. */
  const heavy = row('heavy');
  const plumes = plumeOf.create(root, view, heavy);
  const mushroom = mushroomOf.create(root, boxes, heavy);
  // Blasts' dust is drawn far to near, so the clouds of charges set off together never pop in
  // front of one another
  const dusts = smokeOf.sorted(root, view, dust, puff);
  /** The seconds the effects have run, until when a big charge's are about, until when blasts' dust is, and the rush of air. */
  let clockTime = 0;
  let heavyUntil = -1;
  let dustUntil = -1;
  let windUntil = -1;
  /** Whether the rush of air has listed its particles once, which the overlay draws from then on. */
  let windListed = false;
  /**
   * Until when, in the steps' simulated time, chips and glints may hold a particle, so an idle
   * frame steps neither; and whether they have listed theirs once, empty at first.
   */
  let chipsUntil = -1;
  let glintsUntil = -1;
  let listed = false;
  /** Whether any lamp sheds warm air, its motes streaming into the glints. */
  let warming = false;
  // The rush of air past the eye as a caught wisp surges is an overlay on the finished picture, never hidden
  const winds = particles.create(root, view, {
    label: 'wind',
    capacity: 512,
    step: sim.step,
    place: streak,
    shade: air,
    settings: { gravity: [0, 0, 0], drag: 0 },
  });
  // The first frames step chips and glints alone; the heavy row adds blasts' dust and the rush of
  // air and big charges' bodies. Each steps only while it may hold a particle
  const ordinary = [chips, glints];
  const stepped: particles.Particles[] = [];
  const owned = [plumes, mushroom, dusts, ...ordinary, dust, winds, shells];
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
      life: MOTE_LIFE,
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
    life: WAKE_LIFE,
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
    /** What the world hides: chips, sparks, motes and fireflies. */
    drawings: [chips.drawing, glints.drawing],
    /** A big charge's body as it falls, while `heavy` says one is about. */
    shells: shells.drawing,
    get heavy() {
      return heavy.ready && clockTime <= heavyUntil;
    },
    /**
     * Blasts' dust, and big charges' plumes lit at every pixel or each puff once, while `smoky`
     * says they are about: drawn after everything else, in a pass that binds smoke's `behind` to
     * the scene's depth.
     */
    dust: dusts.drawing,
    plumes: [plumes.drawing, plumes.flat] as const,
    /** A big charge's mushroom, heaped from cloud's cubes, drawn with the clouds. */
    mushroom,
    get smoky() {
      return heavy.ready && clockTime <= Math.max(heavyUntil, dustUntil);
    },
    /** Whether a big charge's plume shows this frame. */
    get plumy() {
      return plumes.shown;
    },
    /** The air rushing past the eye, drawn over the finished picture once `heavy` is ready, while `windy` says it is about. */
    overlay: winds.drawing,
    /**
     * Whether the rush of air past the eye may show: for as long as its particles step, half again
     * their longest life after the last burst or wake, so no frame draws an empty overlay.
     */
    get windy() {
      return heavy.ready && clockTime <= windUntil;
    },

    /** Shows warm air rising over these lamp cells, up to `WARMED` of them. */
    warm(cells: readonly (readonly [number, number, number])[]) {
      warming = cells.length > 0;
      warmth.forEach(({ at, motes }, n) => {
        const cell = cells[n];
        motes.rate = cell ? MOTES : 0;
        if (cell) at.splice(0, 3, cell[0] + 0.5, cell[1] + 1.4, cell[2] + 0.5);
      });
    },

    /**
     * A wisp caught by a body moving along `course`: a flash of cold light where it was, and a rush
     * of air past the eye.
     */
    caught(at: readonly number[], eye: readonly number[], course: readonly number[]) {
      glintsUntil = Math.max(glintsUntil, outlived(sim, 0.9));
      glints.burst({
        count: 140,
        position: [at[0]!, at[1]!, at[2]!],
        scatter: 11,
        color: [1.2, 2.2, 3.2, 1],
        size: 0.22,
        life: 0.9,
      });
      if (!heavy.ready) return;
      windUntil = clockTime + WIND_LIFE * 1.5;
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
        life: WIND_LIFE,
      });
    },

    /** A burst of glowing sparks at a point. */
    burst(at: readonly number[], options: { count: number; scatter: number; color: [number, number, number, number]; size: number; life: number }) {
      glintsUntil = Math.max(glintsUntil, outlived(sim, options.life));
      glints.burst({ ...options, position: [at[0]!, at[1]!, at[2]!] });
    },

    /**
     * Streams cold light past an eye moving at `velocity`, while `surge` is left of a caught wisp's
     * boost: the motes start just ahead and fall behind it.
     */
    trail(eye: readonly number[], velocity: readonly number[], surge: number) {
      wake.rate = surge > 0.05 ? surge * 120 : 0;
      if (wake.rate > 0) windUntil = clockTime + WAKE_LIFE * 1.5;
      for (let axis = 0; axis < 3; axis++) {
        wakeAt[axis] = eye[axis]! + velocity[axis]! * 0.12;
        wakeSpeed[axis] = velocity[axis]! * 0.3;
      }
    },

    /** Throws chips of a kind from the cell it was dug out of. */
    chip(x: number, y: number, z: number, kind: number) {
      const color = COLORS[kind]!;
      chipsUntil = Math.max(chipsUntil, outlived(sim, 0.75));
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
      if (kinds.length > 0) chipsUntil = Math.max(chipsUntil, outlived(sim, 2.2));
      glintsUntil = Math.max(glintsUntil, outlived(sim, 0.9));
      for (const kind of kinds) {
        const color = COLORS[kind]!;
        chips.burst({ count: 24, position, area: [radius * 0.4, radius * 0.3, radius * 0.4], velocity: [0, 9, 0], scatter: 13, color: [color.x, color.y, color.z, 1], size: 0.2, life: 2.2 });
      }
      // Lifted by its spread, so no puff starts in the ground; with the heavy row, which steps and sorts it
      if (heavy.ready) dustUntil = clockTime + DUST_LIFE * 1.5;
      if (heavy.ready) dust.burst({ count: 90, position: [position[0], position[1] + radius * 0.4, position[2]], area: [radius * 0.7, radius * 0.4, radius * 0.7], velocity: [0, 2.5, 0], scatter: 5, color: [0.55, 0.5, 0.44, 1], size: radius * 0.55, life: DUST_LIFE });
      glints.burst({ count: 160, position, scatter: 16, color: [6, 2.4, 0.5, 1], size: 0.25, life: 0.9 });
    },

    /** A fuse burning at a point: a spark or two a frame, or a bright spray of them on a big charge. */
    fizz(at: readonly number[], big = false) {
      glintsUntil = Math.max(glintsUntil, outlived(sim, big ? 0.45 : 0.3));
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
      heavyUntil = Math.max(heavyUntil, clockTime + Math.max(mushroomOf.lastsOf(scale), plumeOf.lastsOf()) + 1);
      plumes.burst(at, scale, radius, heightAt);
      mushroom.burst(at, scale);
    },

    /**
     * Steps the particles by the frame's time, with fireflies around a point while it is night,
     * and heaps a big charge's mushroom as seen from `eye`.
     */
    record(frame: Frame, at: readonly number[], eye: readonly number[], night: boolean) {
      around.splice(0, 3, at[0]!, at[1]! + 1.8, at[2]!);
      flies.rate = night ? SWARM : 0;
      clockTime += frame.dt;
      const since = sim.time;
      const steps = sim.update(frame.dt);
      // Fireflies and lamps' motes stream while they are about, and what this frame's steps owe
      // spawns at the next
      if (night || warming) glintsUntil = Math.max(glintsUntil, outlived(sim, night ? LIFE : MOTE_LIFE));
      // Refilled in place, so a frame makes no list. Each system steps while one of its particles
      // may be alive, until a frame's steps carry them all past their lives and list it empty
      const systems = stepped;
      systems.length = 0;
      if (!listed || since < chipsUntil) systems.push(chips);
      if (!listed || since < glintsUntil) systems.push(glints);
      listed = true;
      if (heavy.ready) {
        if (clockTime <= dustUntil) systems.push(dust);
        if (clockTime <= windUntil || !windListed) systems.push(winds);
        windListed = true;
        if (clockTime <= heavyUntil) systems.push(shells);
      }
      if (systems.length > 0) {
        const pass = frame.encoder.beginComputePass();
        for (const system of systems) system.spawn(pass);
        for (let step = steps; step > 0; step--) {
          for (const system of systems) system.step(pass);
        }
        for (const system of systems) system.compact(pass, sim.ahead);
        if (heavy.ready && clockTime <= dustUntil) dusts.record(pass);
        pass.end();
      }
      plumes.record(frame);
      mushroom.record(frame, eye);
    },

    /** Compiles what the first frames show: chips and glints. */
    initAsync: () => Promise.all(ordinary.map((system) => system.initAsync())),
    /**
     * Compiles big charges' bodies and plumes, the blasts' dust and the rush of air, with `also`,
     * which draws them: until it has, they are left out.
     */
    later: (also: readonly pipelines.Warmable[]) => heavy.start(() => pipelines.compile([plumes, mushroom, dusts, shells, dust, winds, ...also])),
    /** The effects' row: what blasts, caught wisps and big charges add. */
    rows: { heavy },

    destroy() {
      for (const system of owned) system.destroy();
    },
  };
}

export type Effects = ReturnType<typeof create>;
