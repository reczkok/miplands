import { cameras, clock, particles, pipelines, shading, type Frame } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, type TgpuRoot } from 'typegpu';
import type { Boxes } from '../render/boxes.ts';
import { COLORS } from '../world/land.ts';
import { Kind, welling } from '../world/cells.ts';
import { row } from '../app/rows.ts';
import { outlived } from './billows.ts';
import * as mushroomOf from './mushroom.ts';
import * as plumeOf from './plume.ts';
import * as puffsOf from './puffs.ts';

/** Fireflies per second at night and their lifetime in seconds */
const SWARM = 16;
const LIFE = 7;
/** Lamps with rising sparks, and sparks per lamp per second */
const WARMED = 16;
const MOTES = 3.2;
const MOTE_LIFE = 0.68;
/**
 * Streak half width in radians, about half a pixel to two at 1440 px tall. Streaks fade within
 * `NEARING` cells of the eye before the near plane can cut them
 */
const THIN = 0.00035;
const THICK = 0.0011;
const NEARING = [1.8, 5.2] as const;

/** Eye-facing ribbon along about a tenth of a second of velocity */
const streak = (particle: particles.Particle, corner: d.v2f) => {
  'use gpu';
  const along = particle.velocity * 0.11;
  const ray = particle.position - cameras.current.$.position;
  const away = std.length(ray);
  const across = std.cross(particle.velocity, ray);
  const half = std.clamp(particle.size * 0.5, away * THIN, away * THICK);
  const side = across * (half / std.max(std.length(across), 1e-6));
  return particle.position + along * corner.y + side * corner.x;
};

const air = (particle: particles.Particle, local: d.v2f) => {
  'use gpu';
  const life = std.sin((particle.age / particle.life) * Math.PI);
  const edge = (1 - local.x * local.x) * (1 - local.y * local.y);
  const near = std.smoothstep(NEARING[0], NEARING[1], std.distance(particle.position, cameras.current.$.position));
  return d.vec4f(particle.color.xyz * (edge * life * near * particle.color.w), 0);
};

const chip = (particle: particles.Particle, _local: d.v2f) => {
  'use gpu';
  return d.vec4f(particle.color.xyz * shading.incoming(particle.position) * 0.3, 1);
};

const glint = (particle: particles.Particle, local: d.v2f) => {
  'use gpu';
  const life = std.sin((particle.age / particle.life) * Math.PI);
  const pulse = 0.55 + 0.45 * std.sin(particle.age * 4 + particle.seed * 40);
  return particles.glowingDisc(particle, local) * (life * pulse);
};

/** Seconds for a caught wisp's wind burst and its wake */
const WIND_LIFE = 0.4;
const WAKE_LIFE = 0.45;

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
  /** Blast and big-charge systems that `later` compiles after the first frames */
  const heavy = row('heavy');
  const plumes = plumeOf.create(root, boxes, heavy);
  const mushroom = mushroomOf.create(root, boxes, heavy);
  const puffs = puffsOf.create(root, boxes, heavy);

  let clockTime = 0;
  let heavyUntil = -1;
  let windUntil = -1;
  /** The overlay draws the wind's list from its first step on, so it must step once */
  let windListed = false;
  /**
   * Sim time until which chips and glints may still hold a particle, so idle frames skip stepping
   * them; `listed` forces one step to write their initially empty lists
   */
  let chipsUntil = -1;
  let glintsUntil = -1;
  let listed = false;
  let warming = false;

  // Wind draws as an overlay on the finished picture, so the world never hides it
  const winds = particles.create(root, view, {
    label: 'wind',
    capacity: 512,
    step: sim.step,
    place: streak,
    shade: air,
    settings: { gravity: [0, 0, 0], drag: 0 },
  });
  // Before the heavy row is ready only chips and glints step, and each system steps only while it may hold a particle
  const ordinary = [chips, glints];
  const stepped: particles.Particles[] = [];
  const owned = [plumes, mushroom, puffs, ...ordinary, winds];

  // Sparks peeling off each live torch flame tip
  const warmth = Array.from({ length: WARMED }, () => {
    const at: [number, number, number] = [0, 0, 0];
    const motes = glints.stream(0, {
      position: at,
      area: [0.055, 0.035, 0.055],
      velocity: [0, 1.2, 0],
      scatter: 0.28,
      color: [4.2, 1.65, 0.35, 1],
      size: 0.036,
      life: MOTE_LIFE,
    });
    return { at, motes };
  });
  const wakeAt: [number, number, number] = [0, 0, 0];
  const wakeSpeed: [number, number, number] = [0, 0, 0];
  const wake = winds.stream(0, {
    position: wakeAt,
    area: [4.2, 2.8, 4.2],
    velocity: wakeSpeed,
    scatter: 1.4,
    color: [0.16, 0.28, 0.4, 0.65],
    size: 0.045,
    life: WAKE_LIFE * 0.85,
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
    /** Drawn inside the world, which can hide them */
    drawings: [chips.drawing, glints.drawing],
    get heavy() {
      return heavy.ready && (clockTime <= heavyUntil || puffs.active);
    },
    /** Small charges' voxel blast clouds, drawn inside `aloft` */
    dust: puffs.renderer,
    /** Big charges' base surge and shockwave cubes, drawn inside `aloft` */
    plumes: plumes.renderer,
    /** Drawn with the clouds */
    mushroom,
    get plumy() {
      return plumes.shown;
    },
    /** Drawn over the finished picture while `windy` */
    overlay: winds.drawing,
    /** True while wind particles step, 1.5 lifetimes past the last burst or wake, so no frame draws an empty overlay */
    get windy() {
      return heavy.ready && clockTime <= windUntil;
    },

    /** Moves the spark streams in place onto up to `WARMED` flame tips */
    warm(flames: readonly (readonly [number, number, number])[], count = flames.length) {
      const active = Math.min(count, WARMED);
      warming = active > 0;
      for (let n = 0; n < WARMED; n++) {
        const stream = warmth[n]!;
        if (n < active) {
          const tip = flames[n]!;
          stream.motes.rate = MOTES;
          stream.at[0] = tip[0];
          stream.at[1] = tip[1];
          stream.at[2] = tip[2];
        } else {
          stream.motes.rate = 0;
        }
      }
    },

    /** Aurora burst that warms towards gold as `chain` climbs, plus a rush of wind past the eye */
    caught(at: readonly number[], eye: readonly number[], course: readonly number[], chain = 1) {
      const warm = Math.min(1, Math.max(0, (chain - 1) / 3));
      glintsUntil = Math.max(glintsUntil, outlived(sim, 1.05));
      // Core flash
      glints.burst({
        count: 45,
        position: [at[0]!, at[1]!, at[2]!],
        scatter: 7.5,
        color: [3.2 + warm * 2.5, 2.9 + warm * 0.8, 2.0 - warm * 0.8, 1],
        size: 0.24 + warm * 0.06,
        life: 0.55,
      });
      // Outer halo
      glints.burst({
        count: 130 + Math.min(60, (chain - 1) * 20),
        position: [at[0]!, at[1]!, at[2]!],
        scatter: 12 + warm * 3,
        color: [1.1 + warm * 3.8, 2.4 + warm * 0.6, 3.6 - warm * 2.2, 1],
        size: 0.22,
        life: 0.95,
      });
      if (!heavy.ready) return;
      windUntil = Math.max(windUntil, clockTime + WIND_LIFE * 1.5);
      const speed = Math.max(Math.hypot(...course), 1);
      const along = course.map((v) => (v / speed) * 50);
      winds.burst({
        count: 18 + Math.min(10, (chain - 1) * 3),
        position: [eye[0]! + along[0]! * 0.28, eye[1]! + along[1]! * 0.28, eye[2]! + along[2]! * 0.28],
        area: [9, 6, 9],
        velocity: [-along[0]!, -along[1]!, -along[2]!],
        scatter: 4,
        color: [0.3 + warm * 0.38, 0.42 + warm * 0.16, 0.52 - warm * 0.18, 0.7],
        size: 0.04,
        life: WIND_LIFE * 0.85,
      });
    },

    burst(
      at: readonly number[],
      options: { count: number; scatter: number; color: [number, number, number, number]; size: number; life: number },
    ) {
      glintsUntil = Math.max(glintsUntil, outlived(sim, options.life));
      glints.burst({ ...options, position: [at[0]!, at[1]!, at[2]!] });
    },

    /** Streams cold motes from just ahead of the eye while a caught wisp's `surge` lasts */
    trail(eye: readonly number[], velocity: readonly number[], surge: number) {
      wake.rate = surge > 0.12 ? Math.min(70, surge * 55) : 0;
      if (wake.rate > 0) windUntil = Math.max(windUntil, clockTime + WAKE_LIFE * 1.5);
      for (let axis = 0; axis < 3; axis++) {
        wakeAt[axis] = eye[axis]! + velocity[axis]! * 0.12;
        wakeSpeed[axis] = velocity[axis]! * 0.3;
      }
    },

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

    /** Settling puff, or embers for lamps and sparkles for springs and drains */
    placed(x: number, y: number, z: number, kind: number) {
      if (kind === Kind.lamp) {
        glintsUntil = Math.max(glintsUntil, outlived(sim, 0.7));
        glints.burst({
          count: 18,
          position: [x + 0.5, y + 0.55, z + 0.5],
          area: [0.55, 0.5, 0.55],
          velocity: [0, 1.9, 0],
          scatter: 2.2,
          color: [6.5, 3.0, 0.7, 1],
          size: 0.12,
          life: 0.7,
        });
        return;
      }
      if (welling(kind)) {
        glintsUntil = Math.max(glintsUntil, outlived(sim, 0.55));
        glints.burst({
          count: 16,
          position: [x + 0.5, y + 0.65, z + 0.5],
          area: [0.5, 0.35, 0.5],
          velocity: [0, 2.1, 0],
          scatter: 2.0,
          color: [0.55, 1.5, 2.6, 1],
          size: 0.11,
          life: 0.55,
        });
        return;
      }
      const color = COLORS[kind]!;
      chipsUntil = Math.max(chipsUntil, outlived(sim, 0.45));
      chips.burst({
        count: 10,
        position: [x + 0.5, y + 0.5, z + 0.5],
        area: [0.55, 0.55, 0.55],
        velocity: [0, 1.1, 0],
        scatter: 1.5,
        color: [color.x, color.y, color.z, 1],
        size: 0.085,
        life: 0.45,
      });
    },

    blast(at: readonly number[], radius: number, kinds: readonly number[]) {
      const position: [number, number, number] = [at[0]!, at[1]!, at[2]!];
      chipsUntil = Math.max(chipsUntil, outlived(sim, 2.2));
      glintsUntil = Math.max(glintsUntil, outlived(sim, 1.0));
      for (const kind of kinds) {
        const color = COLORS[kind]!;
        chips.burst({
          count: 24,
          position,
          area: [radius * 0.4, radius * 0.3, radius * 0.4],
          velocity: [0, 9.5, 0],
          scatter: 13.5,
          color: [color.x, color.y, color.z, 1],
          size: 0.2,
          life: 2.2,
        });
      }
      if (heavy.ready) puffs.burst(position, radius);
      // Core flash, then streaking embers
      glints.burst({
        count: 18,
        position: [position[0], position[1] + 0.35, position[2]],
        area: [radius * 0.25, radius * 0.22, radius * 0.25],
        scatter: 5.5,
        color: [4.2, 1.7, 0.32, 1],
        size: 0.34,
        life: 0.24,
      });
      glints.burst({ count: 110, position, velocity: [0, 6.5, 0], scatter: 16.5, color: [3.8, 1.45, 0.26, 1], size: 0.16, life: 1.05 });
    },

    /** Sparks intensify and whiten with `urgency`; falling big charges trail smoke */
    fizz(at: readonly number[], big = false, urgency = 0, trailing = false) {
      glintsUntil = Math.max(glintsUntil, outlived(sim, big ? 0.5 : 0.35));
      if (big) {
        glints.burst({
          count: 7,
          position: [at[0]!, at[1]! + 0.75, at[2]!],
          scatter: 5.2 + urgency * 3,
          color: [14, 6 + urgency * 6, 1.4 + urgency * 4.5, 1],
          size: 0.32 + urgency * 0.1,
          life: 0.48,
        });
        if (trailing) {
          chipsUntil = Math.max(chipsUntil, outlived(sim, 0.85));
          chips.burst({
            count: 4,
            position: [at[0]!, at[1]!, at[2]!],
            area: [0.22, 0.22, 0.22],
            velocity: [0, 1.2, 0],
            scatter: 1.4,
            color: [0.24, 0.23, 0.24, 1],
            size: 0.34,
            life: 0.85,
          });
        }
      } else {
        glints.burst({
          count: urgency > 0.55 ? 4 : 2,
          position: [at[0]!, at[1]! + 0.32, at[2]!],
          velocity: [0, 1.5 + urgency * 2.5, 0],
          scatter: 2.4 + urgency * 2.8,
          color: [5.5 + urgency * 7, 2.4 + urgency * 5.2, 0.5 + urgency * 3.5, 1],
          size: 0.09 + urgency * 0.05,
          life: 0.32,
        });
      }
    },

    bounce(at: readonly number[]) {
      glintsUntil = Math.max(glintsUntil, outlived(sim, 0.35));
      glints.burst({
        count: 8,
        position: [at[0]!, at[1]! + 0.1, at[2]!],
        velocity: [0, 2.2, 0],
        scatter: 3.5,
        color: [8, 4.2, 1.1, 1],
        size: 0.08,
        life: 0.32,
      });
    },

    embers(at: readonly number[], radius: number) {
      glintsUntil = Math.max(glintsUntil, outlived(sim, 3.2));
      glints.burst({
        count: 4,
        position: [at[0]!, at[1]! - radius * 0.15, at[2]!],
        area: [radius * 1.15, radius * 0.25, radius * 1.15],
        velocity: [0, 4.2, 0],
        scatter: 1.8,
        color: [6.5, 2.1, 0.35, 1],
        size: 0.22,
        life: 3.0,
      });
    },

    /** Sunlit motes that show gliders where a thermal rises */
    thermal(at: readonly [number, number, number], rise: number) {
      glintsUntil = Math.max(glintsUntil, outlived(sim, 3.4));
      glints.burst({
        count: 3,
        position: [at[0], at[1], at[2]],
        area: [22, 46, 22],
        velocity: [1.4, Math.max(4, rise * 0.65), 1.0],
        scatter: 1.2,
        color: [1.45, 1.28, 0.9, 0.85],
        size: 0.16,
        life: 3.2,
      });
    },

    /** Big charge fireball, mushroom and a dust ring as wide as the crater `radius` */
    plume(at: readonly number[], scale: number, radius: number, heightAt: (x: number, z: number) => number | undefined) {
      heavyUntil = Math.max(heavyUntil, clockTime + Math.max(mushroomOf.lastsOf(scale), plumeOf.lastsOf()) + 1);
      plumes.burst(at, scale, radius, heightAt);
      mushroom.burst(at, scale);
    },

    /** Fireflies gather around `at` at night; `eye` drives mushroom and puff culling */
    record(frame: Frame, at: readonly number[], eye: readonly number[], night: boolean) {
      around[0] = at[0]!;
      around[1] = at[1]! + 1.8;
      around[2] = at[2]!;
      flies.rate = night ? SWARM : 0;
      clockTime += frame.dt;
      const since = sim.time;
      const steps = sim.update(frame.dt);
      // Streams spawn at the next frame's steps, so keep glints stepping while they emit
      if (night || warming) glintsUntil = Math.max(glintsUntil, outlived(sim, night ? LIFE : MOTE_LIFE));
      // Refilled in place to keep steady frames allocation-free. A system steps until its last
      // particle has outlived its life and its list is written empty
      const systems = stepped;
      systems.length = 0;
      if (!listed || since < chipsUntil) systems.push(chips);
      if (!listed || since < glintsUntil) systems.push(glints);
      listed = true;
      if (heavy.ready) {
        if (clockTime <= windUntil || !windListed) systems.push(winds);
        windListed = true;
      }
      if (systems.length > 0) {
        const pass = frame.encoder.beginComputePass();
        for (const system of systems) system.spawn(pass);
        for (let step = steps; step > 0; step--) {
          for (const system of systems) system.step(pass);
        }
        for (const system of systems) system.compact(pass, sim.ahead);
        pass.end();
      }
      puffs.record(frame, eye);
      plumes.record(frame);
      mushroom.record(frame, eye);
    },

    /** Compiles chips and glints for the first frames */
    initAsync: () => Promise.all(ordinary.map((system) => system.initAsync())),
    /** Compiles the heavy systems with `also`, which draws them; they stay off until it finishes */
    later: (also: readonly pipelines.Warmable[]) => heavy.start(() => pipelines.compile([plumes, mushroom, puffs, winds, ...also])),
    rows: { heavy },

    destroy() {
      for (const system of owned) system.destroy();
    },
  };
}

export type Effects = ReturnType<typeof create>;
