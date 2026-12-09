import { cameras, clock, environment, particles, shading, type Frame } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, type TgpuRoot } from 'typegpu';
import { WIND } from '../sim/air.ts';
import * as billowsOf from './billows.ts';
import { outlived } from './billows.ts';
import { Kind } from '../world/cells.ts';
import { COLORS } from '../world/land.ts';

/** Ground colour mixed `toward` the pale dust colour, less on snow and sand */
const DUST = { pale: [0.84, 0.8, 0.72], toward: 0.55 } as const;

/**
 * Landings faster than `from` cells per second throw `puffs` per unit of extra speed, up to `most`,
 * spread `wide` per unit speed, plus `bits` grit or turf bits per puff. Turf keeps `turf` of the dust
 */
const LANDING = { from: 4, puffs: 0.9, most: 24, wide: 0.05, bits: 2.2, turf: 0.15 } as const;
/** Wing-landing slides leave a puff every `every` cells while faster than `from` */
const SLIDE = { every: 0.8, from: 3 } as const;

/** Drop count range by entry speed, foam ring spread factor and foam lifetime */
const SPLASH = { drops: [14, 40], spreads: 5, foam: 1.8 } as const;
/** Splash foam ring: noise clumps around the circle, fine flecks across it, line width over life, and the swell's crest and trough */
const RIPPLE = {
  clumps: 5,
  broken: [0, 0.3],
  flecks: 22,
  wander: 0.025,
  width: [0.045, 0.012],
  crest: 0.07,
  trough: 0.06,
} as const;

/**
 * Rates per second at full `strength` for mist, foam patches and drops at a fall's foot. A tall
 * plunge multiplies mist count and size by up to `plunged` and lifts it at `rises` cells per second
 */
const FALL = {
  mist: 10,
  foam: 4,
  drops: 30,
  out: 0.6,
  size: [0.2, 0.45],
  life: [0.7, 1.3],
  swell: 1.5,
  plunged: 2.2,
  rises: 0.45,
} as const;
/** Per-second budget shared by all falls */
const FALLS = { mist: 60, foam: 14, drops: 90 } as const;
const FALL_KEYS = ['mist', 'foam', 'drops'] as const;

/** Forward-scatter gain and tightness for mist seen against the sun */
const SHEEN = { gain: 0.45, tight: 4 } as const;
const UP = d.vec3f(0, 1, 0);

const Shape = { drop: 0, chip: 1, blade: 2 } as const;

const Puff = particles.schema('Puff', {
  /** Size multiplier reached at end of life */
  swell: d.f32,
  /** Forward scatter, 0 for dust and 1 for mist */
  sheen: d.f32,
});
const Bit = particles.schema('Bit', {
  /** Sun glint, 1 for water */
  sheen: d.f32,
  shape: d.f32,
});
const Foam = particles.schema('Foam', {
  /** Size multiplier reached at end of life */
  spread: d.f32,
  /** 1 for a thin ring, 0 for a patch */
  ring: d.f32,
});

/** Fades in over the first tenth of life and out over the last half */
const fade = (age: number, life: number) => {
  'use gpu';
  const t = age / life;
  return std.smoothstep(0, 0.08, t) * (1 - std.smoothstep(0.45, 1, t));
};

/** World normal of an eye-facing sphere at card position `local` in [-1, 1] */
const ballAt = (local: d.v2f) => {
  'use gpu';
  const camera = cameras.current.$;
  const across = std.min(std.length(local), 1);
  return camera.right * local.x + camera.up * local.y + std.cross(camera.right, camera.up) * std.sqrt(1 - across * across);
};

/**
 * Wrapped sun plus sky light. Big puffs pass an unshadowed `sun`: shadow lookups cost too much over
 * many layers and turn mist in a cliff's shade into a dark disc against the sky
 */
const litBy = (normal: d.v3f, wrap: number, sun: number) => {
  'use gpu';
  const air = shading.settings();
  const sunward = std.saturate((std.dot(normal, shading.towardsSun()) + wrap) / (1 + wrap));
  return air.sunColor * (air.sunIntensity * 0.35 * sunward * sun) + environment.irradiance(normal) * 0.6;
};

export function create(root: TgpuRoot, view: cameras.CustomCamera, options: { readonly shadowedSpray?: boolean } = {}) {
  const sim = clock.fixedStep({ step: 1 / 60 });
  const billows = billowsOf.create(root);

  const puffsOf = (label: string, capacity: number, drag: number, shadowed: boolean) =>
    particles.create(root, view, {
      label,
      capacity,
      bursts: 160,
      particle: Puff,
      step: sim.step,
      blend: 'over',
      place: (particle, corner) => {
        'use gpu';
        const grown = Puff(particle);
        grown.size = particle.size * (1 + (particle.swell - 1) * std.sqrt(particle.age / particle.life));
        // Grow upward so the puff never sinks into the ground or water it rose from
        grown.position.y = particle.position.y + (grown.size - particle.size) * 0.5;
        return particles.facing(grown, corner);
      },
      shade: (particle, local) => {
        'use gpu';
        const t = particle.age / particle.life;
        const lumps = billows.lumps(local, particle.seed * 7.3, 0.6 * t, d.f32(1));
        // Fade near the eye so a puff at the feet never hazes the whole view
        const near = std.smoothstep(0.6, 2.2, std.distance(particle.position, cameras.current.$.position) / std.max(particle.size, 0.5));
        const alpha = particle.color.w * lumps.density * fade(particle.age, particle.life) * near;
        if (alpha <= 0.002) {
          std.discard();
        }

        const camera = cameras.current.$;
        const normal = std.normalize(ballAt(local) - camera.right * lumps.slope.x - camera.up * lumps.slope.y);
        // Mist forward-scatters sunlight when the eye looks toward the sun
        const toward = std.saturate(std.dot(std.neg(cameras.towards(camera, particle.position)), shading.towardsSun()));
        const air = shading.settings();
        let sun = d.f32(1);
        if (shadowed) sun = shading.sunShare(shading.pointAt(particle.position, UP));
        const sheen = air.sunColor * (air.sunIntensity * 0.35 * particle.sheen * SHEEN.gain * std.pow(toward, SHEEN.tight) * sun);
        // Bend normals upward so the scattering far side stays pale
        const light = litBy(std.normalize(std.mix(normal, UP, 0.3 + particle.sheen * 0.3)), 0.6 + particle.sheen, sun) + sheen;
        return d.vec4f(particle.color.xyz * light * alpha, alpha);
      },
      settings: { gravity: [0, 0.3, 0], drag },
    });

  const puffs = puffsOf('mote puffs', 2048, 1.3, false);
  // Phones light fall mist unshadowed because every layer would read the shadow cascades per pixel
  const spray = puffsOf('fall mist', 1024, 2.2, options.shadowedSpray ?? true);

  const bits = particles.create(root, view, {
    label: 'mote bits',
    capacity: 3072,
    // A splash queues a burst per drop, and a landing tree throws several splashes and chip bursts at once
    bursts: 256,
    particle: Bit,
    step: sim.step,
    blend: 'over',
    shade: (particle, local) => {
      'use gpu';
      // Discard bits right at the eye before they fill the view
      if (std.distance(particle.position, cameras.current.$.position) < 0.5) {
        std.discard();
      }
      const chip = particle.shape > 0.5 && particle.shape < 1.5;
      const blade = particle.shape > 1.5;
      const square = std.max(std.abs(local.x), std.abs(local.y));
      const across = std.select(std.select(std.length(local), square, chip), std.max(std.abs(local.x) * 4, std.abs(local.y)), blade);
      if (across > 1) {
        std.discard();
      }

      const t = particle.age / particle.life;
      const normal = std.normalize(ballAt(local * std.select(1, 0.6, chip)));
      const half = std.normalize(shading.towardsSun() + cameras.towards(cameras.current.$, particle.position));
      const air = shading.settings();
      const glint = air.sunColor * (air.sunIntensity * 0.5 * particle.sheen * std.pow(std.saturate(std.dot(normal, half)), 16));
      const alpha = std.smoothstep(1, 0.7, across) * (1 - std.smoothstep(0.7, 1, t)) * particle.color.w;
      return d.vec4f((particle.color.xyz * litBy(normal, 0.2, d.f32(1)) + glint) * alpha, alpha);
    },
    settings: { gravity: [0, -20, 0], drag: 0.35 },
  });

  const foam = particles.create(root, view, {
    label: 'mote foam',
    capacity: 512,
    particle: Foam,
    step: sim.step,
    blend: 'over',
    // Lies flat just above the water
    place: (particle, corner) => {
      'use gpu';
      const size = particle.size * (1 + (particle.spread - 1) * std.sqrt(particle.age / particle.life));
      return particle.position + d.vec3f(corner.x, 0, corner.y) * size;
    },
    shade: (particle, local) => {
      'use gpu';
      const t = particle.age / particle.life;
      const r = std.length(local);
      const fading = std.smoothstep(0, 0.06, t) * (1 - t) * (1 - t);
      const lit = particle.color.xyz * litBy(UP, 0.5, d.f32(1));
      if (particle.ring < 0.5) {
        // Patch broken into flecks by the billows
        const flecks = std.smoothstep(-0.15, 0.35, billows.billowAt(local * 2.6 + particle.seed * 9.1).x + 0.3 - 0.5 * t);
        const alpha = particle.color.w * std.smoothstep(1, 0.35, r) * flecks * fading;
        if (alpha <= 0.002) {
          std.discard();
        }
        return d.vec4f(lit * alpha, alpha);
      }

      // Ring broken into clumps along its length, thinning as it spreads
      const around = perlin2d.sample((local / std.max(r, 1e-4)) * RIPPLE.clumps + particle.seed * 13.7 + t * 0.8);
      const clumps = std.smoothstep(RIPPLE.broken[0], RIPPLE.broken[1], around + 0.1 * (1 - t));
      const fine = perlin2d.sample(local * RIPPLE.flecks + particle.seed * 5.3);
      const flecks = std.smoothstep(-0.2, 0.25, fine + 0.15 * (1 - t));
      const width = std.mix(RIPPLE.width[0], RIPPLE.width[1], t);
      const line = std.abs(r - 0.9 - around * RIPPLE.wander);
      const foamed = particle.color.w * (1 - std.smoothstep(0, width, line)) * clumps * flecks * fading;

      // A lit crest inside the ring and a soft trough ahead make it read as a moving wave
      const swell = (1 - t) * (1 - t) * std.smoothstep(0, 0.08, t);
      const crest = std.exp(-std.pow((r - 0.82) / 0.05, 2)) * RIPPLE.crest * swell;
      const trough = std.exp(-std.pow((r - 0.97) / 0.04, 2)) * RIPPLE.trough * swell;
      const alpha = foamed + trough;
      if (alpha + crest <= 0.002) {
        std.discard();
      }
      return d.vec4f(lit * (foamed + crest), alpha);
    },
    settings: { gravity: [0, 0, 0], drag: 0.9 },
  });

  const systems = [puffs, spray, bits, foam];

  /**
   * Sim time until which each system may hold a particle, so idle frames record no pass. The first
   * frame steps everything once to write empty lists and bake the billows
   */
  const until = new Map<particles.System, number>(systems.map((system) => [system, -1]));
  let listed = false;
  const stepped: (typeof systems)[number][] = [];
  const burst = <S extends particles.Schema>(system: particles.Particles<S>, thrown: particles.Burst<S>) => {
    until.set(system, Math.max(until.get(system)!, outlived(sim, thrown.life ?? 1, thrown.variance)));
    system.burst(thrown);
  };

  /** Totals all falls requested since last frame, and the share of it the budget allows */
  const asked = { mist: 0, foam: 0, drops: 0 };
  const share = { mist: 1, foam: 1, drops: 1 };

  const dustOf = (kind: number): [number, number, number] => {
    const own = COLORS[kind] ?? COLORS[Kind.soil]!;
    const toward = kind === Kind.snow ? 0.2 : kind === Kind.sand ? 0.35 : DUST.toward;
    return [own.x + (DUST.pale[0] - own.x) * toward, own.y + (DUST.pale[1] - own.y) * toward, own.z + (DUST.pale[2] - own.z) * toward];
  };
  /** Low dust rolling out from the feet plus grit, or blades and seeds off turf */
  const kick = (at: readonly number[], count: number, speed: number, kind: number) => {
    const [wide, out] = [0.25 + speed * LANDING.wide, 2 + speed * 0.2];
    const turf = kind === Kind.grass || kind === Kind.leaf;
    const color = dustOf(kind);
    const puffed = Math.max(1, Math.round(count * (turf ? LANDING.turf : 1)));
    const turn = Math.random() * Math.PI * 2;

    for (let n = 0; n < puffed; n++) {
      const angle = turn + (n / puffed) * Math.PI * 2;
      const [cos, sin] = [Math.cos(angle), Math.sin(angle)];
      burst(puffs, {
        count: 1,
        position: [at[0]! + cos * wide, at[1]! + 0.12, at[2]! + sin * wide],
        area: [0.08, 0.04, 0.08],
        velocity: [cos * out, 0.15, sin * out],
        scatter: 0.3,
        color: [...color, 0.5],
        size: 0.18 + speed * 0.012,
        life: 0.6 + speed * 0.02,
        fields: { swell: 2.4, sheen: 0 },
      });
    }

    const flung = Math.round(count * LANDING.bits);
    const position: [number, number, number] = [at[0]!, at[1]! + 0.1, at[2]!];
    const thrown = {
      area: [wide, 0.05, wide] as [number, number, number],
      velocity: [0, 3 + speed * 0.12, 0] as [number, number, number],
      scatter: 1.5 + speed * 0.08,
    };

    if (turf) {
      const blade = COLORS[Kind.grass]!;
      // Blades read paler than the turf they fly over, and seeds paler still
      const lifted = { ...thrown, velocity: [0, 4 + speed * 0.15, 0] as [number, number, number] };
      burst(bits, {
        count: flung,
        position,
        ...lifted,
        color: [blade.x * 1.5 + 0.08, blade.y * 1.35 + 0.06, blade.z * 1.2, 1],
        size: 0.16,
        life: 0.9,
        variance: 0.3,
        fields: { sheen: 0, shape: Shape.blade },
      });
      burst(bits, {
        count: flung,
        position,
        ...lifted,
        color: [0.95, 0.88, 0.6, 1],
        size: 0.03,
        life: 1,
        variance: 0.3,
        fields: { sheen: 0, shape: Shape.drop },
      });
    } else {
      const own = COLORS[kind] ?? COLORS[Kind.soil]!;
      burst(bits, {
        count: flung,
        position,
        ...thrown,
        color: [own.x, own.y, own.z, 1],
        size: 0.04,
        life: 0.6,
        variance: 0.3,
        fields: { sheen: 0, shape: Shape.chip },
      });
    }
  };

  return {
    /** Foam first so it lies under bits and puffs */
    drawings: [foam.drawing, bits.drawing, puffs.drawing, spray.drawing],

    landed(at: readonly number[], speed: number, kind: number) {
      if (speed < LANDING.from) return;
      const count = Math.min(LANDING.most, Math.round((speed - LANDING.from) * LANDING.puffs) + 3);
      kick(at, count, speed, kind);
    },

    tookOff(at: readonly number[], kind: number) {
      kick(at, 3, 2, kind);
    },

    /** `along` is the distance slid this frame after a wing landing */
    slid(at: readonly number[], speed: number, kind: number, along: number) {
      if (speed < SLIDE.from || Math.random() > along / SLIDE.every) return;
      kick(at, 2, speed * 0.5, kind);
    },

    broke(x: number, y: number, z: number, kind: number, count: number) {
      const own = COLORS[kind] ?? COLORS[Kind.wood]!;
      burst(bits, {
        count,
        position: [x + 0.5, y + 0.5, z + 0.5],
        area: [0.4, 0.4, 0.4],
        velocity: [0, 2.5, 0],
        scatter: 2.5,
        color: [own.x * 1.3, own.y * 1.3, own.z * 1.3, 1],
        size: 0.12,
        life: 0.9,
        variance: 0.4,
        fields: { sheen: 0, shape: Shape.chip },
      });
    },

    splash(at: readonly number[], speed: number) {
      const [x, y, z] = [at[0]!, at[1]!, at[2]!];
      const count = Math.round(SPLASH.drops[0] + (SPLASH.drops[1] - SPLASH.drops[0]) * Math.min(1, speed / 25));
      // A crown of drops, each on its own arc
      const turn = Math.random() * Math.PI * 2;
      for (let n = 0; n < count; n++) {
        const angle = turn + (n / count) * Math.PI * 2;
        const [cos, sin, out] = [Math.cos(angle), Math.sin(angle), 1.6 + speed * 0.08 + Math.random()];
        burst(bits, {
          count: 1,
          position: [x + cos * 0.8, y + 0.1, z + sin * 0.8],
          area: [0.1, 0, 0.1],
          velocity: [cos * out, 4.5 + speed * 0.15 + Math.random() * 2, sin * out],
          scatter: 0.4,
          color: [0.92, 0.96, 1, 1],
          size: 0.022,
          life: 1.1,
          fields: { sheen: 1, shape: Shape.drop },
        });
      }
      // Spreading foam ring plus a faint patch where the body went in
      burst(foam, {
        count: 1,
        position: [x, y + 0.04, z],
        area: [0, 0, 0],
        velocity: [0, 0, 0],
        scatter: 0,
        color: [0.88, 0.94, 0.96, 0.9],
        size: 0.7,
        life: SPLASH.foam,
        fields: { spread: SPLASH.spreads, ring: 1 },
      });
      burst(foam, {
        count: 1,
        position: [x, y + 0.03, z],
        area: [0, 0, 0],
        velocity: [0, 0, 0],
        scatter: 0,
        color: [0.88, 0.94, 0.96, 0.3],
        size: 0.5,
        life: 0.8,
        fields: { spread: 1.4, ring: 0 },
      });
      burst(puffs, {
        count: 4,
        position: [x, y + 0.4, z],
        area: [0.8, 0.1, 0.8],
        velocity: [0, 1.5, 0],
        scatter: 0.8,
        color: [0.92, 0.95, 0.98, 0.3],
        size: 0.35,
        life: 0.5,
        fields: { swell: 2, sheen: 1 },
      });
    },

    /** `strength` and `plunge` are 0 to 1; `away` is the unit ground direction the water leaves in */
    fall(at: readonly number[], strength: number, plunge: number, dt: number, away: readonly [number, number]) {
      const [x, y, z] = [at[0]!, at[1]!, at[2]!];
      const grows = 1 + (FALL.plunged - 1) * plunge;
      const [mist, patches, drops] = [FALL.mist * strength * grows * dt, FALL.foam * strength * dt, FALL.drops * strength * dt];
      asked.mist += mist;
      asked.foam += patches;
      asked.drops += drops;
      const [ax, az] = away;
      // Scale by last frame's budget share across all falls
      if (Math.random() < mist * share.mist) {
        const size = (FALL.size[0] + (FALL.size[1] - FALL.size[0]) * strength) * grows;
        burst(spray, {
          count: 1,
          position: [x + ax * 0.4, y + 0.08 + 0.2 * plunge, z + az * 0.4],
          area: [0.45, 0.03 + 0.15 * plunge, 0.45],
          velocity: [ax * FALL.out + WIND[0] * 0.3, 0.12 + FALL.rises * plunge, az * FALL.out + WIND[1] * 0.3],
          scatter: 0.35,
          color: [0.95, 0.97, 1, 0.2 + 0.15 * strength + 0.1 * plunge],
          size,
          life: FALL.life[0] + (FALL.life[1] - FALL.life[0]) * Math.random(),
          fields: { swell: FALL.swell, sheen: 1 },
        });
      }
      if (Math.random() < patches * share.foam) {
        burst(foam, {
          count: 1,
          position: [x + ax * 0.5, y + 0.04, z + az * 0.5],
          area: [0.4, 0, 0.4],
          velocity: [ax * 1.4, 0, az * 1.4],
          scatter: 0.4,
          color: [0.95, 0.97, 1, 0.6],
          size: 0.5 + 0.4 * strength,
          life: 2.4,
          fields: { spread: 2.4, ring: 0 },
        });
      }
      const thrown = drops * share.drops;
      const count = Math.floor(thrown) + (Math.random() < thrown % 1 ? 1 : 0);
      if (count)
        burst(bits, {
          count,
          position: [x + ax * 0.4, y + 0.2, z + az * 0.4],
          area: [0.5, 0.1, 0.5],
          velocity: [ax * 1.5, 4.5, az * 1.5],
          scatter: 2 + 1.5 * strength,
          color: [0.92, 0.96, 1, 1],
          size: 0.06,
          life: 0.8,
          fields: { sheen: 1, shape: Shape.drop },
        });
    },

    record(frame: Frame) {
      for (const key of FALL_KEYS) {
        share[key] = Math.min(1, (FALLS[key] * frame.dt) / Math.max(asked[key], 1e-6));
        asked[key] = 0;
      }

      const since = sim.time;
      const steps = sim.update(frame.dt);
      // Refilled in place to keep steady frames allocation-free
      stepped.length = 0;
      for (const system of systems) if (!listed || since < until.get(system)!) stepped.push(system);
      listed = true;
      if (stepped.length === 0) return;

      const pass = frame.encoder.beginComputePass();
      billows.bake(pass);
      for (const system of stepped) system.spawn(pass);
      for (let step = steps; step > 0; step--) for (const system of stepped) system.step(pass);
      for (const system of stepped) system.compact(pass, sim.ahead);
      pass.end();
    },

    initAsync: () => Promise.all([...systems.map((system) => system.initAsync()), billows.initAsync()]),

    destroy() {
      for (const system of systems) system.destroy();
      billows.destroy();
    },
  };
}

export type Motes = ReturnType<typeof create>;
