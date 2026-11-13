import {
  bloom,
  cameras,
  exposure,
  finish,
  images,
  lighting,
  passes,
  pipelines,
  taa,
  table,
  targets,
  tone,
  type Frame,
  type Surface,
} from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import { mat4 } from 'wgpu-matrix';
import * as blocksOf from './blocks.ts';
import * as bodiesOf from './bodies.ts';
import * as creaturesOf from './creatures.ts';
import * as effectsOf from './effects.ts';
import * as facesOf from './faces.ts';
import * as grassOf from './grass.ts';
import * as highlightOf from './highlight.ts';
import { Kind } from './cells.ts';
import * as playerOf from './player.ts';
import * as shadowOf from './shadow.ts';
import * as skyOf from './sky.ts';
import * as terrainOf from './terrain.ts';
import * as waterOf from './water.ts';
import * as wispsOf from './wisps.ts';
import * as airOf from './air.ts';
import * as birdsOf from './birds.ts';

const FOV = 1.05;
/** How much wider the view grows at full gliding speed, and the speeds it widens between. */
const RUSH = 0.3;
const RUSHING = [12, 55] as const;
/** How much wider the view kicks out as a caught wisp's surge starts, on wings and on foot. */
const KICK = [0.34, 0.12] as const;
/** How far the camera banks for each radian a second the view turns on open wings, and at most. */
const BANK = 0.14;
const BANKED = 0.4;
/** Warm air over a lamp: how wide its column, how high it reaches and how fast it rises at its foot. */
const THERMAL = { radius: 6, height: 110, rise: 16 } as const;
/**
 * The view's near plane on the ground, and how it moves out with the eye's height over the land
 * so the far ranges keep their depth precision; the far plane lies past the farthest level.
 */
const NEAR = 0.15;
const NEAR_PER_HEIGHT = 0.02;
const NEAR_MOST = 3;
const FAR = 24000;
const KNOLLS = 5;
/**
 * Where the player starts, on the south shore of a lake, and the way they face: across the water to
 * a range of mountains, the low sun to their left. They stand on the ground there once it is known.
 */
export const SPAWN = { position: [3850.5, 60, -2735.5], yaw: 0.35, pitch: -0.06 } as const;

/** Warms the lights and cools the shadows, after the tone curve. */
const grade = (color: d.v3f, _uv: d.v2f) => {
  'use gpu';
  const light = std.saturate(tone.luminance(color) * 1.8);
  return color * std.mix(d.vec3f(0.9, 0.95, 1.12), d.vec3f(1.04, 1, 0.94), light);
};

export interface Options {
  /** Smooths edges over time. Default true. */
  readonly smooth?: boolean;
  /** The blocks' patterns, the layers of `public/blocks.png`. Default plain faces. */
  readonly blocks?: readonly images.Picture[];
}

export async function createScene(root: TgpuRoot, surface: Surface, options: Options = {}) {
  const view = cameras.custom(root);
  const blocks = blocksOf.create();
  /** Every lamp's cell, whose warm air lifts open wings. */
  const warm = new Map<string, readonly [number, number, number]>();
  const updraft = (x: number, y: number, z: number) => {
    let rise = 0;
    for (const [cx, cy, cz] of warm.values()) {
      const above = y - cy;
      const off = Math.hypot(x - cx - 0.5, z - cz - 0.5) / THERMAL.radius;
      if (above > 0 && above < THERMAL.height && off < 1) {
        rise = Math.max(rise, THERMAL.rise * (1 - off * off) * (1 - above / THERMAL.height));
      }
    }
    return Math.max(rise, air.updraft(x, y, z));
  };
  const player = playerOf.create({ solid: blocks.solid, wet: blocks.wet, updraft });
  const terrain = terrainOf.create(root);
  const showLevels = root.createUniform(d.u32);
  const time = root.createUniform(d.f32);
  const faces = facesOf.create(root, terrain, showLevels, options.blocks);
  const aimed = highlightOf.create(root);
  const lamps = table.create(root, lighting.PointLight, {
    capacity: 24,
    defaults: { ...lighting.WHITE, color: [1, 0.55, 0.22], intensity: 7, range: 12 },
  });
  const shadow = shadowOf.create(root, view, terrain, { length: skyOf.DAY });
  const day = skyOf.create(root, lamps, time, shadow.sunlit);
  const { light } = day;
  const air = airOf.create(terrain.surfaceAt, () => 1 - day.night);
  const grass = grassOf.create(terrain, time, showLevels);
  const effects = effectsOf.create(root, view);
  const creatures = creaturesOf.create(blocks, player, KNOLLS, effects.spark, Math.random, (x, y, z) =>
    effects.chip(Math.floor(x), Math.floor(y) - 1, Math.floor(z), blocks.get(Math.floor(x), Math.floor(y) - 1, Math.floor(z))),
  );
  const bodies = bodiesOf.create(root, creatures, lamps);
  const wisps = wispsOf.create(root, terrain.surfaceAt);
  const birds = birdsOf.create(root, air);

  const screen = targets.create(root, surface, {
    hdr: { format: 'rgba16float', sampled: true },
    depth: { format: 'depth32float', sampled: true },
    // The land with the sea laid over it, which the sea draws while it reads the land
    lit: { format: 'rgba16float', sampled: true },
  });
  const aa = taa.create(root, {
    source: () => screen.textures.lit,
    depth: () => screen.textures.depth,
    camera: view,
    // A gentler blend and a wider clamp than the defaults settle jittered edges of grass and
    // far shores, which otherwise change from frame to frame on a still view
    settings: { blend: 0.07, spread: 1.4 },
  });
  aa.enable(options.smooth !== false);
  const land = () => ({ depth: screen.textures.depth, land: screen.textures.hdr });
  const sea = waterOf.create(land(), terrain, time, day.cloudsAlong);
  const scene = passes
    .create(root, screen, { hdr: passes.color, depth: passes.depth }, { jitter: aa.jitter })
    .pipe(view.inject())
    .beneath(light.inject());
  // The sea draws over the finished land, whose depth and colour it reads
  const over = passes
    .create(root, screen, { lit: passes.color }, { jitter: aa.jitter, shared: { scenery: sea.part } })
    .pipe(view.inject())
    .pipe(day.sky.inject())
    .beneath(light.inject());
  // The sea's surface into the depth the sea read, for TAA to follow
  const level = passes
    .create(root, screen, { depth: passes.depth }, { jitter: aa.jitter })
    .pipe(view.inject());
  const drawn = [
    scene.add(faces.drawing),
    scene.add(faces.handover),
    scene.add(faces.rings),
    scene.add(grass.drawing),
    scene.add(bodies.renderer),
    scene.add(wisps.renderer),
    scene.add(birds.renderer),
    scene.add(day.background),
    scene.add(aimed.drawing),
    ...effects.drawings.map((drawing) => scene.add(drawing)),
  ];
  const water = over.add(sea.drawing);
  const surfaced = [level.add(sea.surface)];
  // The air rushing past the eye, over the finished picture, where nothing in the world hides it
  const overlay = passes.create(root, surface).pipe(view.inject());
  const rushing = [overlay.add(effects.overlay)];
  const kept = { clear: false } as const;
  const still = [shadow.add(faces.caster)];
  const moving = [shadow.add(bodies.renderer)];

  const glow = bloom.create(root, { source: aa });
  const adapted = exposure.create(root, { source: aa, settings: { lowest: 0.05, highest: 24 } });
  /** The night the exposure was last set for: a dark scene keeps a low key and a capped exposure. */
  let keyed = -1;
  const final = finish.create(root, {
    format: surface.format,
    source: aa,
    glow,
    exposure: adapted,
    grade,
    settings: { vignette: 0.22, glowIntensity: 0.1 },
  });

  const compiling = performance.now();
  await pipelines.compile([terrain, faces, shadow, day, effects, scene, over, level, aa, glow, adapted, final, overlay]);
  const compiled = performance.now() - compiling;

  player.position.splice(0, 3, ...SPAWN.position);
  player.face(SPAWN.yaw, SPAWN.pitch);
  let selected: number = Kind.soil;
  let levels = false;
  let started = false;
  /** Lamps' lights, by their cell. */
  const lit = new Map<string, table.RowId<typeof lighting.PointLight>>();
  const projection = mat4.create();
  const looking = mat4.create();
  let fov = FOV;
  let roll = 0;
  let cpu = 0;

  function put(x: number, y: number, z: number, kind: number) {
    const cell = `${x},${y},${z}`;
    warm.delete(cell);
    if (kind === Kind.lamp) warm.set(cell, [x, y, z]);
    effects.warm([...warm.values()]);
    const was = lit.get(cell);
    if (was !== undefined) {
      lamps.remove(was);
      lit.delete(cell);
    }
    if (kind === Kind.lamp && lit.size < 16) {
      lit.set(cell, lamps.add({ position: [x + 0.5, y + 0.5, z + 0.5] }));
    }
    blocks.set(x, y, z, kind);
  }

  return {
    /** The camera the picture and the shadow's cascades follow. */
    view,
    player,
    blocks,
    /** The scene's targets, for tests that read the picture before TAA. */
    screen,
    creatures,
    terrain,
    faces,
    day,
    wisps,
    put,

    get selected() {
      return selected;
    },
    /** Chooses the kind that `place` puts down, 1 to 7. */
    select(kind: number) {
      selected = kind;
    },

    /** Strikes the Cinderknoll the player aims at, or digs out the cell behind it. */
    dig() {
      const { aim } = player;
      const direction = playerOf.facing(player.yaw, player.pitch);
      const knoll = creatures.aimed(player.eye, direction, playerOf.REACH);
      if (knoll >= 0) return creatures.hit(knoll);
      if (!aim.found) return;
      effects.chip(aim.x, aim.y, aim.z, blocks.get(aim.x, aim.y, aim.z));
      put(aim.x, aim.y, aim.z, Kind.air);
    },

    /** Puts the selected kind against the side the player aims at. */
    place() {
      const { aim } = player;
      const [x, y, z] = [aim.x + aim.nx, aim.y + aim.ny, aim.z + aim.nz];
      if (aim.found && !player.overlaps(x, y, z)) put(x, y, z, selected);
    },

    /** Shows each level in a colour of its own, or the land again. */
    toggleLevels() {
      levels = !levels;
      showLevels.write(levels ? 1 : 0);
    },

    /** What the frames cost: the milliseconds pipelines took to compile and the scene's own CPU work. */
    stats: () => ({ compiled, cpu, faces: faces.counts }),

    /** Takes the picture as it is at once, after a jump of place or hour. */
    settle() {
      aa.reset();
      adapted.reset();
    },

    frame(frame: Frame) {
      const began = performance.now();
      if (screen.fit()) sea.part.replace(land());
      if (blocks.ready) {
        if (!started) {
          const [x, , z] = player.position.map(Math.floor) as [number, number, number];
          player.position[1] = blocks.ground(x, z);
          creatures.scatter();
        }
        started = true;
        player.update(frame.dt);
        creatures.daylight(day.dark);
        creatures.update(frame.dt);
      }
      bodies.update(frame.dt);
      const caught = wisps.update(frame.dt, player.position);
      if (caught) {
        player.boost();
        const course = player.gliding ? player.velocity : playerOf.facing(player.yaw, 0).map((v) => v * 6);
        effects.caught(caught, player.eye, course);
      }
      aimed.aim(player.aim);
      time.write(frame.time);

      // On open wings the view widens with speed and banks into turns
      const { eye, gliding, velocity } = player;
      const speed = gliding ? Math.hypot(...velocity) : 0;
      const rush = Math.min(1, Math.max(0, (speed - RUSHING[0]) / (RUSHING[1] - RUSHING[0])));
      const ease = (rate: number) => 1 - Math.exp(-rate * frame.dt);
      const kick = player.surge * (gliding ? KICK[0] : KICK[1]);
      fov += (FOV + RUSH * rush + kick - fov) * ease(caught ? 30 : 3);
      const bank = gliding ? Math.max(-BANKED, Math.min(BANKED, -player.turning * BANK)) : 0;
      roll += (bank - roll) * ease(4);
      const [dx, dy, dz] = playerOf.facing(player.yaw, player.pitch);
      // Up leans towards the view's right as the camera banks right
      const side = Math.hypot(dx, dz) || 1;
      const up = [(-dz / side) * Math.sin(roll), Math.cos(roll), (dx / side) * Math.sin(roll)];
      const clearance = eye[1] - (terrain.surfaceAt(eye[0], eye[2])?.height ?? eye[1]);
      const near = Math.min(NEAR_MOST, Math.max(NEAR, clearance * NEAR_PER_HEIGHT));
      mat4.perspective(fov, surface.width / surface.height, near, FAR, projection);
      mat4.lookAt(eye, [eye[0] + dx, eye[1] + dy, eye[2] + dz], up, looking);
      view.write(looking, projection);

      effects.wind(eye, gliding ? velocity.map((v) => v * (1 + player.surge)) : [0, 0, 0]);
      effects.trail(eye, gliding ? velocity : [0, 0, 0], player.surge);
      birds.update(frame.dt, eye[0], eye[2]);
      effects.record(frame, player.position, day.dark);
      day.update(frame, eye);
      if (Math.abs(day.night - keyed) > 0.01) {
        keyed = day.night;
        adapted.settings.patch({ key: 0.18 - 0.15 * keyed, highest: 24 - 21 * keyed });
        glow.settings.patch({ threshold: 1 - 0.75 * keyed });
      }
      lamps.flush();
      const regions = terrain.record(frame, blocks, eye[0], eye[2]);
      faces.record(frame, regions);
      const bodiesNear = creatures.actors.some((actor, i) => creatures.shown(i) && Math.hypot(actor.x - eye[0], actor.z - eye[2]) < shadowOf.AROUND * 1.5);
      shadow.record(frame, day.hour, skyOf.towards, still, moving, bodiesNear, (regions >> 1) | (regions & 1), (regions & 0b111) !== 0);
      scene.record(frame, drawn);
      over.record(frame, water);
      level.record(frame, surfaced, kept);
      aa.record(frame);
      glow.record(frame);
      adapted.record(frame);
      final.record(frame, surface.view(frame));
      overlay.record(frame, rushing, kept);
      cpu += (performance.now() - began - cpu) * 0.05;
    },

    destroy() {
      for (const made of [glow, adapted, aa, level, over, overlay, scene, screen, day, shadow, bodies, wisps, birds, effects, lamps, faces, terrain]) {
        made.destroy();
      }
    },
  };
}

export type Loam = Awaited<ReturnType<typeof createScene>>;
