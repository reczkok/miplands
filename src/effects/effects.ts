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

/** Fireflies born a second at night, each living about `LIFE` seconds. */
const SWARM = 16;
const LIFE = 7;
/** Lamps whose warm air shows as rising sparks, and the sparks each sheds a second. */
const WARMED = 16;
const MOTES = 3.2;
const MOTE_LIFE = 0.68;
/**
 * A streak's half width as seen from its distance, in radians: about half a pixel to two of a
 * picture 1,440 tall. Within `NEARING` cells of the eye it fades out, before the near plane cuts it.
 */
const THIN = 0.00035;
const THICK = 0.0011;
const NEARING = [1.8, 5.2] as const;

/**
 * A thin streak along a particle's velocity, as long as a tenth of a second of it: a ribbon
 * turned about its line to face the eye, `size` wide within `THIN` and `THICK`.
 */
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

/** The seconds the rush of air past the eye lasts, a caught wisp's burst of it and its wake's motes. */
const WIND_LIFE = 0.4;
const WAKE_LIFE = 0.45;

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
  /** What blasts and big charges add, which `later` compiles after the first frames. */
  const heavy = row('heavy');
  const plumes = plumeOf.create(root, boxes, heavy);
  const mushroom = mushroomOf.create(root, boxes, heavy);
  const puffs = puffsOf.create(root, boxes, heavy);
  /** The seconds the effects have run, until when a big charge's are about, and the rush of air. */
  let clockTime = 0;
  let heavyUntil = -1;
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
  // air. Each steps only while it may hold a particle
  const ordinary = [chips, glints];
  const stepped: particles.Particles[] = [];
  const owned = [plumes, mushroom, puffs, ...ordinary, winds];
  // Warm air over torches: crisp glowing sparks peeling off each live deformed flame tip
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
  // A caught wisp's surge leaves a subtle brief wake of light at the periphery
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
    /** What the world hides: chips, sparks, motes and fireflies. */
    drawings: [chips.drawing, glints.drawing],
    get heavy() {
      return heavy.ready && (clockTime <= heavyUntil || puffs.active);
    },
    /** Volumetric 3D voxel blast clouds for small charges, drawn inside `aloft`. */
    dust: puffs.renderer,
    /** Crisp 3D voxel base-surge collar and shockwave cubes for big charges, drawn inside `aloft`. */
    plumes: plumes.renderer,
    /** A big charge's mushroom, heaped from cloud's cubes, drawn with the clouds. */
    mushroom,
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

    /** Updates warm rising sparks in place at these live flame tip positions, up to `WARMED` of them. */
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

    /**
     * A wisp caught by a body moving along `course`: an aurora burst (shifting warmer gold as
     * `chain` climbs) and a rush of air past the eye.
     */
    caught(at: readonly number[], eye: readonly number[], course: readonly number[], chain = 1) {
      const warm = Math.min(1, Math.max(0, (chain - 1) / 3));
      glintsUntil = Math.max(glintsUntil, outlived(sim, 1.05));
      // Warm luminous star-heart core flash
      glints.burst({
        count: 45,
        position: [at[0]!, at[1]!, at[2]!],
        scatter: 7.5,
        color: [3.2 + warm * 2.5, 2.9 + warm * 0.8, 2.0 - warm * 0.8, 1],
        size: 0.24 + warm * 0.06,
        life: 0.55,
      });
      // Outer aurora / golden-ribbon halo burst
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
      wake.rate = surge > 0.12 ? Math.min(70, surge * 55) : 0;
      if (wake.rate > 0) windUntil = Math.max(windUntil, clockTime + WAKE_LIFE * 1.5);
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

    /** Subtle settling puff when a block is placed, with warm embers on lamps and water sparkles on springs/drains. */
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

    /**
     * A blast at a point: incandescent fireball flash, fiery arcing embers, terrain chips flung
     * out in their colours, layered charcoal smoke and warm earthen dust, and a burst of sparks.
     */
    blast(at: readonly number[], radius: number, kinds: readonly number[]) {
      const position: [number, number, number] = [at[0]!, at[1]!, at[2]!];
      chipsUntil = Math.max(chipsUntil, outlived(sim, 2.2));
      glintsUntil = Math.max(glintsUntil, outlived(sim, 1.0));
      for (const kind of kinds) {
        const color = COLORS[kind]!;
        chips.burst({ count: 24, position, area: [radius * 0.4, radius * 0.3, radius * 0.4], velocity: [0, 9.5, 0], scatter: 13.5, color: [color.x, color.y, color.z, 1], size: 0.2, life: 2.2 });
      }
      // Volumetric 3D voxel blast cloud (matching Miplands' clouds & mushroom)
      if (heavy.ready) puffs.burst(position, radius);
      // Crisp fiery core flash + fast streaking embers & sparks
      glints.burst({ count: 18, position: [position[0], position[1] + 0.35, position[2]], area: [radius * 0.25, radius * 0.22, radius * 0.25], scatter: 5.5, color: [4.2, 1.7, 0.32, 1], size: 0.34, life: 0.24 });
      glints.burst({ count: 110, position, velocity: [0, 6.5, 0], scatter: 16.5, color: [3.8, 1.45, 0.26, 1], size: 0.16, life: 1.05 });
    },

    /** A fuse burning at a point: sparks intensify and whiten with `urgency`, and falling big charges trail smoke. */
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

    /** Crisp iron-clink spark burst when a thrown bomb bounces off rock or terrain. */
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

    /** Slow rising magma embers drifting up out of a scorched crater bowl. */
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

    /** Subtle sunlit rising motes inside a daytime thermal updraft so gliders can spot lift in the sky. */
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

    /** Compiles what the first frames show: chips and glints. */
    initAsync: () => Promise.all(ordinary.map((system) => system.initAsync())),
    /**
     * Compiles big charges' bodies and plumes, the blasts' voxel smoke and the rush of air, with `also`,
     * which draws them: until it has, they are left out.
     */
    later: (also: readonly pipelines.Warmable[]) => heavy.start(() => pipelines.compile([plumes, mushroom, puffs, winds, ...also])),
    /** The effects' row: what blasts, caught wisps and big charges add. */
    rows: { heavy },

    destroy() {
      for (const system of owned) system.destroy();
    },
  };
}

export type Effects = ReturnType<typeof create>;
