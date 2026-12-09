import {
  bindings,
  bloom,
  cameras,
  exposure,
  finish,
  images,
  lighting,
  owner,
  passes,
  pipelines,
  table,
  targets,
  tone,
  type Frame,
  type Surface,
} from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import tgpu, { d, std, type Configurable, type TgpuRoot } from 'typegpu';
import * as chargesOf from '../effects/charges.ts';
import * as effectsOf from '../effects/effects.ts';
import * as leavesOf from '../effects/leaves.ts';
import * as motesOf from '../effects/motes.ts';
import * as timberOf from '../effects/timber.ts';
import * as torchesOf from '../effects/torches.ts';
import * as boxesOf from '../render/boxes.ts';
import * as cloudsOf from '../render/clouds.ts';
import * as facesOf from '../render/faces.ts';
import * as foliage from '../render/foliage.ts';
import * as grassOf from '../render/grass.ts';
import * as pebblesOf from '../render/pebbles.ts';
import * as sheetOf from '../render/sheet.ts';
import * as skyOf from '../render/sky.ts';
import * as standsOf from '../render/stands.ts';
import * as taa from '../render/taa.ts';
import * as airOf from '../sim/air.ts';
import * as birdsOf from '../sim/birds.ts';
import * as bodiesOf from '../sim/bodies.ts';
import * as playerOf from '../sim/player.ts';
import * as stiltsOf from '../sim/stilts.ts';
import * as wispsOf from '../sim/wisps.ts';
import * as editorOf from '../terrain/editor.ts';
import * as cacheOf from '../terrain/editor/cache.ts';
import * as deriveOf from '../terrain/editor/derive.ts';
import * as giOf from '../terrain/core/gi.ts';
import * as shadowOf from '../terrain/shadow.ts';
import * as terrainOf from '../terrain/terrain.ts';
import * as brushesOf from '../tools/brushes.ts';
import * as highlightOf from '../tools/highlight.ts';
import * as causticsOf from '../water/caustics.ts';
import * as fallsOf from '../water/falls.ts';
import * as fluidOf from '../water/fluid.ts';
import * as waterOf from '../water/water.ts';
import * as blocksOf from '../world/blocks.ts';
import { boxOf, LEAVE, type Delta } from '../world/bricks.ts';
import { Kind, LEVEL, SEA, woody } from '../world/cells.ts';
import { surfaceOf, wetOf } from '../world/land.ts';
import * as recipesOf from '../world/recipes.ts';
import { METAL_PRESETS, STAIN_PRESETS } from '../world/stain.ts';
import * as treesOf from '../world/trees.ts';
import * as actionsOf from './actions.ts';
import * as cameraOf from './camera.ts';
import * as groundOf from './ground.ts';
import * as lightsOf from './lights.ts';
import * as moodOf from './mood.ts';
import { PHONE } from './reach.ts';
import { row, type Rows } from './rows.ts';
import * as scalingOf from './scaling.ts';
import { off } from './suspects.ts';

export type { Aim, Command, Verb } from './actions.ts';
export { FAR, FOV, nearFor } from './camera.ts';
export { UPSCALE } from './scaling.ts';

/** Downward pour speed per unit of fall churn, capped at `top`, within `reach` columns */
const POURS = { speed: 1.5, top: 3, reach: 1.5 } as const;
/** Lamp thermal column radius, height and rise speed at its foot */
const THERMAL = { radius: 6, height: 110, rise: 16 } as const;
/** Above this height over the nearby land the closest blade is a third of a pixel, so lawn and pebbles are skipped */
const LAWN_CLEAR = 320;
/** Max simulated seconds per frame; excess time is dropped, never carried */
export const CATCHUP = 0.1;
/** Noise cells before the cached gradients repeat */
const GRADIENTS = 256;

const DETAIL = ['twigs', 'leaves'] as const;

/**
 * Each preset draws the same world in less detail, and all but `low` resolve to full size through
 * TAA. None sharpen because sharpening speckles the ground's crisp texels
 */
export const QUALITY = {
  low: { upscale: 2, without: DETAIL, clouds: false },
  medium: { upscale: scalingOf.UPSCALE, reactive: 0.3, without: DETAIL, fastFlightScale: true, clouds: true },
  high: { upscale: scalingOf.UPSCALE, reactive: 0.3, without: [], clouds: true },
  max: { upscale: 1, share: 0.75, reactive: 0.3, without: [], clouds: true },
} as const satisfies Record<string, Preset & Pick<Options, 'clouds'>>;

export type Preset = Pick<Options, 'upscale' | 'share' | 'reactive' | 'sharpen' | 'without' | 'fastFlightScale'>;

/** South shore of a lake, facing the mountains across the water; the height snaps to the ground once loaded */
export const SPAWN = { position: [3850.5, 60, -2735.5], yaw: 0.35, pitch: 0.04 } as const;

/** Skips draw calls while a dynamic system is empty */
const gated = (drawn: passes.Drawn, active: () => boolean): passes.Drawn => ({
  draw(pass) {
    if (active()) drawn.draw(pass);
  },
  initAsync: () => drawn.initAsync(),
  destroy: () => drawn.destroy(),
  [Symbol.dispose]: () => drawn[Symbol.dispose](),
});

const ruleHasKind = (rule: number, kind: number) =>
  (rule & LEAVE) === kind || ((rule >>> 5) & LEAVE) === kind || ((rule >>> 10) & LEAVE) === kind;

/** Glass and stained cells standing in the bricks, counted from each edit's rules before and after */
function createGlassCount() {
  const count = {
    cells: 0,
    stained: 0,
    take(deltas: readonly Delta[]) {
      for (const delta of deltas) {
        if (delta.by < 0) continue;
        const none = count.cells === 0 && count.stained === 0;
        if (none && delta.op !== undefined && !ruleHasKind(delta.op, Kind.glass) && !ruleHasKind(delta.op, Kind.stained)) continue;
        const { before, after } = delta;
        for (let i = 0; i < before.length; i++) {
          const hadGlass = ruleHasKind(before[i]!, Kind.glass);
          const hasGlass = ruleHasKind(after[i]!, Kind.glass);
          if (hasGlass !== hadGlass) count.cells += hasGlass ? 1 : -1;
          const hadStained = ruleHasKind(before[i]!, Kind.stained);
          const hasStained = ruleHasKind(after[i]!, Kind.stained);
          if (hasStained !== hadStained) count.stained += hasStained ? 1 : -1;
        }
      }
    },
  };
  return count;
}

export interface Options {
  /** Low heaped cloud layer. Compiled into the pipelines, so changing it takes a reload. Default false */
  readonly clouds?: boolean;
  /** Smaller list capacities force overflow in tests. Default `clouds.ROOMS` */
  readonly cloudRooms?: cloudsOf.Rooms;
  /** Shows a line of text to the player */
  readonly tell?: (words: string) => void;
  /** Deferred rows wait for this before compiling, keeping the initial load uncontended */
  readonly after?: Promise<unknown>;
  readonly stats?: boolean;
  /** TAA. Default true */
  readonly smooth?: boolean;
  /** Layers of `public/blocks.png`. Default plain faces */
  readonly blocks?: readonly images.Picture[];
  /** Records fade coverage into `probeMin` and `probeSum` after the land, for tests */
  readonly coverage?: boolean;
  /** Underwater sun shafts. Default true */
  readonly shafts?: boolean;
  /** Per-side downscale of the drawn world; above 1, TAA resolves it `UPSCALE` times up and the finish scales the rest. Default 1 */
  readonly upscale?: number;
  /** Shrinks the drawn region during fast powered flight */
  readonly fastFlightScale?: boolean;
  /** Per-side share of the surface TAA resolves a downscaled world to; the finish scales the rest. Default 1 */
  readonly resolved?: number;
  /** Per-side share the preset draws the world at, multiplied by `world`. Default 1 */
  readonly share?: number;
  /** Per-side share of the preset's drawn size, from the World setting. Default 1 */
  readonly world?: number;
  /** TAA history rejection for moving water and translucent drawings. Default 0 */
  readonly reactive?: number;
  /** TAA sharpening from 0 to 1. Default 0 */
  readonly sharpen?: number;
  /**
   * GPU milliseconds for the whole picture, met by drawing the world down to half size per side.
   * Uses timestamp queries when available and smoothed frame intervals otherwise
   */
  readonly budget?: number;
  /** Target frame rate for interval-based dynamic resolution without `timestamp-query`, 0 for uncapped. Default 60 */
  readonly fps?: number;
  /** Editor tile pool size, for tests */
  readonly pooled?: number;
  /** Plants the recipe bench and spawns the player there */
  readonly treeBench?: boolean;
  /** Restores the player's pose, e.g. when rebuilding after a lost device. Default `SPAWN` or the bench's, on the ground */
  readonly place?: { readonly position: readonly [number, number, number]; readonly yaw: number; readonly pitch: number };
  /** Outlines the aimed cell; stills turn it off. Default true */
  readonly aim?: boolean;
  /** Load progress from 0 to 1 per stage, for the loading screen */
  readonly progress?: (stage: 'trees' | 'shaders', share: number) => void;
  /** Called once every first-frame pipeline has started compiling */
  readonly asked?: () => void;
  /** Called once every first-frame pipeline has compiled */
  readonly compiled?: () => void;
  /** Carried wood stays visible when twigs are omitted */
  readonly without?: readonly ('twigs' | 'leaves')[];
  /** View bob on foot and while swimming. Default true */
  readonly bob?: boolean;
  /** Smaller GPU allocations, such as a 1024 shadow map, for constrained or recovering startups. Default false */
  readonly lean?: boolean;
  /** `'standard'` is single-bounce shelter, `'multi'` is real-time multi-bounce voxel GI. Default `'standard'` */
  readonly gi?: 'standard' | 'multi';
  /** Called once if the initial terrain volume mirror exhausts its retries */
  readonly onMirrorFailure?: (error: unknown) => void;
}

export async function createScene(root: TgpuRoot, surface: Surface, options: Options = {}) {
  // Owned resources compile at load and free at `destroy`; ones made later, like leaves, compile when made
  const own = owner('The scene was destroyed.');
  const view = cameras.custom(root, { reversed: true });
  const benched = options.treeBench;
  const leanMode = options.lean || off.has('lean');

  // Outside the volume the land height comes from the level maps; every edit needs the water's admission
  const blocks = blocksOf.create(
    (x, z) => terrain.landAt(x, z),
    (draft) => terrain.water.reserveEdit(draft),
  );
  let editor: ReturnType<typeof editorOf.create> | undefined;
  const planted = benched ? recipesOf.BENCH : [];
  const library = await recipesOf.bake(planted, (share) => options.progress?.('trees', share));
  const recipes = own(recipesOf.create(root, planted, library));
  const terrain = own(
    terrainOf.create(
      root,
      (editing) =>
        (editor = editorOf.create(root, blocks, editing, {
          ...(leanMode && { size: Math.floor(cacheOf.CACHE / 2) }),
          pooled: options.pooled ?? (leanMode ? Math.floor(deriveOf.POOL / 2) : undefined),
          onMirrorFailure: options.onMirrorFailure,
        })),
      recipes,
      { onMirrorFailure: options.onMirrorFailure, giAllocated: !PHONE && !leanMode },
    ),
  );
  const trees = own(treesOf.create(root, terrain, recipes, library));

  const shown = root.createUniform(facesOf.Shown);
  /** Patched into `shown` once a frame */
  const showing = {
    levels: 0,
    frame: 0,
    drawn: [0, 0] as [number, number],
    focal: 1,
    depths: [0, 0] as [number, number],
    resolved: 1,
    twigs: options.without?.includes('twigs') ? 0 : 1,
    world: 1,
    gi: 0,
    giFrom: 0,
    flags: 0,
    stain: [...STAIN_PRESETS[0].rgb, STAIN_PRESETS[0].prism] as [number, number, number, number],
    metal: [...METAL_PRESETS[0].rgb, METAL_PRESETS[0].rough] as [number, number, number, number],
  };
  let stainIndex = 0;
  let metalIndex = 0;
  const time = root.createUniform(d.f32);
  const fluid = own(fluidOf.create(root, terrain));
  const falls = own(
    fallsOf.create(root, fluid, time, (position) => {
      'use gpu';
      return terrain.shelterAt(position, d.f32(1));
    }),
  );

  /** Volume cells, falling back to the last-read level maps outside the volume */
  const solid = (x: number, y: number, z: number) =>
    blocks.holds(x, z) ? blocks.solid(x, y, z) : y < (blocks.top(x, z) ?? Number.NEGATIVE_INFINITY);
  /** Fluid surface at the feet, then volume sea outside the fluid window, else undefined */
  const waterAt = (x: number, y: number, z: number) => {
    const top = fluid.surfaceAtPoint(x, y, z);
    if (top !== undefined) return top;
    return blocks.holds(Math.floor(x), Math.floor(z)) ? (blocks.wet(x, y, z) ? LEVEL : null) : undefined;
  };
  /** The water's surface over a point in water, in the fluid window or the volume's sea, else undefined */
  const waterOver = (x: number, y: number, z: number) => {
    const top = fluid.surfaceAtPoint(x, y, z);
    if (typeof top === 'number') return top;
    return blocks.wet(x, y, z) ? LEVEL : undefined;
  };
  /** Water drift at a point, plus the downpour of any fall landing in the ground interval */
  const current = (x: number, y: number, z: number): [number, number, number] | undefined => {
    const drift = fluid.currentAt(x, y, z);
    if (!drift) return undefined;
    let churn = 0;
    if (drift.ground) {
      for (const spot of fluid.churning()) {
        if (Math.abs(spot.x - x) < POURS.reach && Math.abs(spot.z - z) < POURS.reach) churn = Math.max(churn, spot.churn);
      }
    }
    return [drift.x, -Math.min(POURS.top, churn * POURS.speed), drift.z];
  };
  // Fast flight clears trees inside the volume and the mapped land or sea beyond it
  const skimmed = (x: number, z: number) => {
    const [cx, cz] = [Math.floor(x), Math.floor(z)];
    const mapped = terrain.heightAt(x, z);
    return blocks.holds(cx, cz) ? Math.max(blocks.roof(cx, cz) ?? 0, mapped ?? 0) : mapped;
  };

  const scaling = scalingOf.create(root, surface, own, options);
  // Sized to the drawn region so passes load and store no tiles outside the picture
  const screen = own(
    targets.create(
      root,
      scaling.screen,
      {
        hdr: { format: 'rgba16float', sampled: true },
        depth: { format: 'depth32float', sampled: true },
        // Land with the sea composited over it; the sea writes here while reading `hdr`
        lit: { format: 'rgba16float', sampled: true },
        // Fluid window water that the sea reads where it covers the land
        waterline: { format: 'rgba32uint', sampled: true },
        // Nearest land depth where levels fade, shared by the fades
        nearest: { format: 'depth32float', sampled: true },
        // Far water boxes, nearest first
        boxes: { format: 'depth32float' },
        ...(options.coverage
          ? { probeMin: { format: 'rgba16float', sampled: true }, probeSum: { format: 'rgba16float', sampled: true } }
          : {}),
      },
      { resolution: scaling.drawnShare },
    ),
  );
  type ScreenTarget = keyof typeof screen.textures;
  /** Screen targets each sampling part binds, by key, at creation and again after every resize */
  const sampled = {
    nearest: { nearest: 'nearest' },
    behind: { depth: 'depth' },
    land: { depth: 'depth', land: 'hdr', waterline: 'waterline', nearest: 'nearest' },
    beds: { depth: 'depth', land: 'hdr', nearest: 'nearest' },
  } as const satisfies Record<string, Record<string, ScreenTarget>>;
  const pick = <F extends Readonly<Record<string, ScreenTarget>>>(from: F) =>
    Object.fromEntries(Object.entries(from).map(([key, name]) => [key, screen.textures[name]])) as {
      [K in keyof F]: (typeof screen.textures)[F[K]];
    };
  function recordScreen<W extends passes.Writes>(
    frame: Frame,
    description: passes.Description<W>,
    drawings: passes.Drawn | readonly passes.Drawn[],
    begin?: passes.BeginOptions<W>,
  ) {
    if (scaling.drawnShare() === 1) {
      description.record(frame, drawings, begin);
      return;
    }
    const pass = description.begin(frame, begin);
    const { width, height } = screen.regions.hdr;
    pass.setScissorRect(0, 0, width, height);
    if ('draw' in drawings) drawings.draw(pass);
    else for (const drawing of drawings) drawing.draw(pass);
    pass.end();
  }

  // Cached noise gradients shared by land, sea, vapour and grass
  const gradients = own(perlin2d.staticCache({ root, size: d.vec2u(GRADIENTS) }));
  const stands = own(standsOf.create(root, gradients));
  const faces = own(
    facesOf.create(root, terrain, shown, view, pick(sampled.nearest).nearest, stands, options.blocks, {
      anisotropy: PHONE ? 4 : 8,
      lean: leanMode,
      time,
    }),
  );
  const fadesRead = bindings.share(root, { nearest: faces.nearest });
  const aimed = own(options.aim === false ? undefined : highlightOf.create(root));

  const lamps = own(
    table.create(root, lighting.PointLight, {
      capacity: 28,
      defaults: { ...lighting.WHITE, color: [1, 0.62, 0.26], intensity: 16, range: 22 },
    }),
  );
  const shadow = own(
    shadowOf.create(root, view, terrain, { length: skyOf.DAY }, faces.casting, {
      size: leanMode || PHONE ? 1024 : 2048,
      casts: facesOf.CASTS,
    }),
  );
  const sheet = own(sheetOf.create(root, time));
  const boxes = own(boxesOf.create(root));
  const banks = own(options.clouds ? cloudsOf.create(root, sheet.weather, boxes, options.cloudRooms) : undefined);

  /** Sun transmittance through the high sheet and the low cloud */
  const cloudAt = banks
    ? (position: d.v3f) => {
        'use gpu';
        return sheet.shadowAt(position) * banks.shadowAt(position);
      }
    : sheet.shadowAt;
  // A crown samples the sun once above its trunk
  const crownSun = (cell: d.v3f, top: number) => {
    'use gpu';
    const over = foliage.overOf(cell, top);
    return shadow.sunAt(over) * cloudAt(over);
  };
  const pointSun = (position: d.v3f) => {
    'use gpu';
    return shadow.sunAt(position) * cloudAt(position);
  };
  const airSky = (position: d.v3f) => {
    'use gpu';
    return terrain.shelterAt(position, d.f32(1));
  };
  const airInfo = (position: d.v3f) => {
    'use gpu';
    return terrain.shelterInfoAt(position, d.f32(1));
  };
  const day = own(
    skyOf.create(root, lamps, view, sheet.weather, {
      sunlit: shadow.sunlit,
      sunAt: shadow.sunAt,
      cloudAt,
      airCloudAt: sheet.shadowAt,
      skyAt: airSky,
      airInfoAt: airInfo,
    }),
  );
  const { light } = day;
  // Wired after `day` because the light reads the clouds' shadow
  banks?.light(light.inject());
  /** Reuses the day's cached direction for the current hour */
  const towardsAt = (hour: number) => (hour === day.hour ? day.towards : skyOf.towards(hour));
  const air = airOf.create(terrain, () => 1 - day.night);

  // Matches the main pass's injections so the grass kernel reads the same resources
  const drawnBy = (cfg: Configurable) =>
    light.inject()(cfg).pipe(view.inject()).with(foliage.crownSun, crownSun).with(foliage.pointSun, pointSun).pipe(gradients.inject());
  const grass = own(grassOf.create(root, terrain, drawnBy, time, shown, faces.lawnInk));
  const pebbles = pebblesOf.create(terrain, faces.propInk, shown);

  const effects = own(effectsOf.create(root, view, boxes));
  const charges = own(chargesOf.create(root));
  const torches = own(torchesOf.create(root));
  const motes = own(motesOf.create(root, view, { shadowedSpray: !PHONE }));

  const previewRow = row('brush preview');
  const fillRow = row('brush fill');
  /** Deferred work compiled after the first frames, each in its own row */
  const rows: Rows = {
    edits: terrain.rows.edits!,
    tiles: terrain.rows.tiles,
    far: row('far water'),
    heavy: effects.rows.heavy,
    preview: previewRow,
    fill: fillRow,
    leaves: row('leaves'),
    // Compiles only once multi-bounce GI is enabled
    gi: row('gi'),
  };
  /**
   * Leaves compile behind the first frames on every preset, for the bursts off dug and felled
   * crowns; `leafy` also sheds them from near crowns in the wind and draws them all the while
   */
  let leafy = !options.without?.includes('leaves');
  let leaves: ReturnType<typeof leavesOf.create> | undefined;
  let fallen: passes.Drawn | undefined;
  const shed: timberOf.Juice['shed'] = (x, y, z, kind, count, shedding) => {
    if (rows.leaves.ready) leaves?.shed(x, y, z, kind, count, shedding);
  };
  // Leaves rest on the ground or float on the water over it
  const restAt = (column: d.v2i) => {
    'use gpu';
    const held = fluid.columnAt(column);
    const word = faces.waterAt(0, column - terrain.where.$.levels[0].xy);
    const still = std.select(d.f32(-1e4), surfaceOf(word), wetOf(word));
    const flowing = std.select(d.f32(-1e4), held.x + held.y, held.y > 0.05);
    const surface = std.max(still, flowing);
    return d.vec2f(std.max(held.x, surface), d.f32(surface > held.x));
  };

  const stilts = stiltsOf.create(
    { landAt: (x, z) => terrain.landAt(x, z), waterAt: fluid.waterAt, revision: () => terrain.mapsRevision, readings: fluid.readings },
    (x, y, z, size) => bodies.ripple(x, y, z, size),
  );
  const bodies = own(bodiesOf.create(root, stilts));
  /** Felled trees toppling whole, and the bark and wood chunks they break into */
  const timber = own(
    timberOf.create(
      root,
      boxes,
      faces,
      terrain,
      {
        groundAt: (x, z) => (blocks.holds(x, z) ? blocks.ground(x, z) : (terrain.heightAt(x + 0.5, z + 0.5) ?? -Infinity)),
        waterAt: waterOver,
      },
      { motes, shed },
      () => showing.twigs !== 0,
    ),
  );
  const wisps = own(wispsOf.create(root, terrain));
  const lights = lightsOf.create(own, {
    blocks,
    lamps,
    effects,
    torches,
    wisps,
    stream: fluid.stream,
    tell: (words) => options.tell?.(words),
  });
  const { sources } = lights;

  /** Lamp thermals, terrain lift and wisps; the strongest wins */
  const updraft = (x: number, y: number, z: number) => {
    let rise = 0;
    sources.lamps(
      Math.floor(x - THERMAL.radius),
      Math.floor(z - THERMAL.radius),
      Math.ceil(x + THERMAL.radius),
      Math.ceil(z + THERMAL.radius),
      (cx, cy, cz) => {
        const above = y - cy;
        const off = Math.hypot(x - cx - 0.5, z - cz - 0.5) / THERMAL.radius;
        if (above > 0 && above < THERMAL.height && off < 1) {
          rise = Math.max(rise, THERMAL.rise * (1 - off * off) * (1 - above / THERMAL.height));
        }
      },
    );
    return Math.max(rise, air.updraft(x, y, z), wisps.updraft(x, y, z));
  };
  const player = playerOf.create({
    solid,
    water: waterAt,
    current,
    updraft,
    surface: skimmed,
    firm: (x, y, z) => solid(x, y, z) && !woody(blocks.get(x, y, z)),
    roof: (x, z) => (blocks.holds(x, z) ? blocks.roof(x, z) : blocks.top(x, z)),
  });

  /** Land edits that invalidate thermals, wisps and stilts where they reach */
  const changes = blocks.bricks.reader();
  const glassChanges = blocks.bricks.reader();
  own(() => {
    changes.close();
    glassChanges.close();
  });
  const glass = createGlassCount();
  const { refused, answered } = actionsOf.refusalsOf((words) => options.tell?.(words), terrain.rows.edits!);
  const brushes = own(
    brushesOf.create(
      root,
      {
        ground: groundOf.create(terrain, fluid, blocks),
        blocks,
        solid,
        kindAt: (x, z) => terrain.surfaceAt(x, z)?.kind,
        waterAt: fluid.waterAt,
        stream: fluid.stream,
        player: () => player.cells,
        refused,
        told: answered,
        // Refill the volume from the restored bricks after a fresh GPU copy
        restored: () => terrain.refill(1),
      },
      { previewRow, fillRow, tell: options.tell },
    ),
  );
  const birds = own(birdsOf.create(root, air, boxes));

  const aa = own(
    taa.create(root, {
      source: () => screen.textures.lit,
      region: screen.regions.lit,
      size: scaling.resolve,
      depth: () => screen.textures.depth,
      camera: view,
      // A gentler blend and wider clamp than the defaults settle shimmering grass and far shore edges on a still view
      settings: { blend: 0.07, spread: 1.4, reactive: options.reactive ?? 0 },
      sharpen: options.sharpen ?? 0,
      cross: PHONE,
    }),
  );
  if (options.smooth === false) aa.enable(false);
  const caustics = own(causticsOf.create(root));
  const sea = own(
    waterOf.create(root, pick(sampled.land), terrain, time, sheet, fluid, shown, faces, caustics, { shafts: options.shafts !== false }),
  );

  // Reversed depth: 1 at the near plane, 0 at the far
  const depthed = { jitter: aa.jitter, depthClear: 0, depthCompare: 'greater' } as const;
  // Undithered nearest land where levels fade, then the depth of the pixels the fades keep, so the
  // main pass shades only what stays in front
  const nearest = own(passes.create(root, screen, { nearest: passes.depth }, depthed).pipe(view.inject()));
  const fades = own(passes.create(root, screen, { depth: passes.depth }, { ...depthed, shared: fadesRead }).pipe(view.inject()));
  const scene = own(
    passes
      .create(root, screen, { hdr: passes.color, depth: passes.depth }, { ...depthed, label: 'main', shared: fadesRead })
      .pipe(view.inject())
      .pipe((cfg) => cfg.with(foliage.crownSun, crownSun).with(foliage.pointSun, pointSun))
      .pipe(gradients.inject())
      .beneath(light.inject()),
  );
  // Window water and far water boxes for the sea to read, nearest first. Their depth starts as a
  // copy of the land's so anything behind the land fails the depth test before shading
  const boxed = own(
    passes
      .create(root, screen, { waterline: fluidOf.waterline, boxes: passes.depth }, { ...depthed, shared: { beds: sea.beds } })
      .pipe(view.inject()),
  );
  // The sea draws over the finished land, reading its depth and colour
  const over = own(
    passes
      .create(root, screen, { lit: passes.color }, { jitter: aa.jitter, shared: { scenery: sea.part } })
      .pipe(view.inject())
      .pipe(gradients.inject())
      .pipe(day.sky.inject())
      .beneath(light.inject()),
  );
  // Writes the sea surface into depth for TAA reprojection
  const level = own(passes.create(root, screen, { depth: passes.depth }, depthed).pipe(view.inject()));
  // Airborne things drawn over the sea, depth-tested against everything including the sea surface
  const aloft = own(
    passes
      .create(root, screen, { lit: passes.color, depth: passes.depth }, depthed)
      .pipe(view.inject())
      .pipe(gradients.inject())
      .pipe(day.sky.inject())
      .beneath(light.inject()),
  );

  // Named main-pass parts in drawing order, so measures can omit one. The sky part also holds the
  // aim outline and, once its row is ready, Level's underwater preview
  const blades = grass.drawings.map((drawing) => scene.add(drawing));
  const pebbled = scene.add(pebbles.drawing);
  /** Skipped when the eye is high over the land */
  const lawn: readonly passes.Drawn[] = [...blades, pebbled];
  const parts: { readonly name: string; readonly drawn: passes.Drawn[] }[] = [
    { name: 'terrain', drawn: [scene.add(faces.drawing)] },
    { name: 'far land', drawn: [scene.add(faces.rings), scene.add(faces.fading)] },
    // Recipe twigs only exist on the bench
    { name: 'detail', drawn: [...blades, pebbled, ...(benched ? [scene.add(faces.twigs)] : []), scene.add(faces.woodTwigs)] },
    {
      name: 'bodies',
      drawn: [
        scene.add(bodies.renderer),
        scene.add(wisps.renderer),
        scene.add(birds.renderer),
        gated(scene.add(charges.renderer), () => charges.active),
        gated(scene.add(torches.renderer), () => torches.active),
        gated(scene.add(timber.renderer), () => timber.active),
        gated(scene.add(timber.drawing), () => timber.falling),
      ],
    },
    {
      name: 'sky',
      drawn: [scene.add(day.background), ...(aimed ? [scene.add(aimed.drawing)] : [])],
    },
  ];
  let omitted: string | undefined;
  const mainOf = () => parts.flatMap((part) => (part.name === omitted ? [] : part.drawn));
  let mainDrawn = mainOf();
  let mainHigh = mainDrawn.filter((drawn) => !lawn.includes(drawn));
  let lawnShown = true;
  const regroupMain = () => {
    mainDrawn = mainOf();
    mainHigh = mainDrawn.filter((drawn) => !lawn.includes(drawn));
  };

  const nearestOf = [nearest.add(faces.nearestDepth[0]), nearest.add(faces.nearestDepth[1])];
  const fading = [fades.add(faces.depth), fades.add(faces.handoverDepth), fades.add(faces.fadingDepth)];
  const fadingWithBlades = [...fading, ...grass.depths.map((drawing) => fades.add(drawing))];
  const waves = [boxed.add(fluid.water), boxed.add(fluid.shelves), boxed.add(sea.tops)];
  /** Per pixel, the lowest level whose fade keeps the land and how many levels do */
  function createFadeProbe() {
    const config = { jitter: aa.jitter, shared: fadesRead };
    const min = own(passes.create(root, screen, { probeMin: passes.color, depth: passes.depth }, config).pipe(view.inject()));
    const sum = own(passes.create(root, screen, { probeSum: passes.color, depth: passes.depth }, config).pipe(view.inject()));
    const { nearest, counted } = faces.coverage;
    return { min, sum, least: [min.add(nearest[0]), min.add(nearest[1])], counts: [sum.add(counted[0]), sum.add(counted[1])] };
  }
  const fadeProbe = options.coverage ? createFadeProbe() : undefined;
  const water = over.add(sea.drawing);
  const surfaced = [level.add(sea.surface), level.add(fluid.waterDepth), level.add(fluid.shelvesDepth), level.add(sea.topsDepth)];
  const floating = [
    ...(banks ? banks.renderers.map((drawn) => aloft.add(drawn)) : []),
    aloft.add(falls.nearest),
    aloft.add(falls.blocks),
    aloft.add(bodies.rings),
    gated(aloft.add(faces.glass), () => glass.cells + glass.stained > 0),
    ...effects.drawings.map((drawing) => aloft.add(drawing)),
    ...motes.drawings.map((drawing) => aloft.add(drawing)),
  ];
  /** `aloft` with and without heavy effects, rebuilt by `regroup` */
  let airborne: readonly passes.Drawn[] = floating;
  let heavyAirborne: readonly passes.Drawn[] = floating;

  // Overlay on the finished picture: wind, which nothing hides, and the brush ring, which fades by scene depth
  const ringBehind = brushesOf.behind.bind(pick(sampled.behind));
  const overlay = own(passes.create(root, surface, { shared: { behind: ringBehind } }).pipe(view.inject()));
  const still = [...faces.casters, ...(benched ? [faces.twigCaster] : []), faces.woodTwigCaster].map((caster) => shadow.add(caster));
  const moving = [
    shadow.add(bodies.renderer),
    gated(shadow.add(timber.renderer), () => timber.active),
    gated(shadow.add(timber.caster), () => timber.falling),
  ];

  const cleared = { hdr: { clear: ['hdr'] }, waves: { clear: ['waterline'] } } as const;
  const kept = { clear: false } as const;
  /**
   * Seeds the boxes depth with the land's so water behind the land fails the depth test before
   * shading. Depth copies take whole textures, which works because both targets share a size
   */
  const underWaves = (frame: Frame) => {
    const { depth, boxes } = screen.textures;
    root.unwrap(frame.encoder).copyTextureToTexture({ texture: root.unwrap(depth) }, { texture: root.unwrap(boxes) }, depth.props.size);
  };
  const read = <F extends Readonly<Record<string, ScreenTarget>>>(
    part: { readonly resources: object; replace(resources: ReturnType<typeof pick<F>>): void },
    from: F,
  ) => ({
    part: part as { readonly resources: Readonly<Record<string, unknown>> },
    from: from as Readonly<Record<string, ScreenTarget>>,
    refill: () => part.replace(pick(from)),
  });
  const screenPass = <W extends passes.Writes>(
    name: string,
    pass: passes.Description<W>,
    row: {
      readonly when?: () => boolean;
      readonly draws: () => passes.Drawn | readonly passes.Drawn[];
      readonly begin?: () => passes.BeginOptions<W> | undefined;
      readonly before?: (frame: Frame) => void;
      readonly writes: readonly (keyof W & ScreenTarget)[];
      readonly reads?: readonly ReturnType<typeof read>[];
      /** Skips the screen scissor, which would overrun reduced targets */
      readonly reduced?: boolean;
    },
  ) => ({
    name,
    when: row.when,
    writes: row.writes as readonly ScreenTarget[],
    reads: row.reads ?? [],
    record(frame: Frame) {
      row.before?.(frame);
      if (row.reduced) pass.record(frame, row.draws(), row.begin?.());
      else recordScreen(frame, pass, row.draws(), row.begin?.());
    },
  });

  const nearestRead = read(faces.nearest, sampled.nearest);
  /** Recording order; each pass reads only what an earlier one wrote */
  const screenPasses = [
    screenPass('nearest', nearest, { draws: () => nearestOf, begin: scaling.worldBegins, writes: ['nearest'] }),
    screenPass('fades', fades, {
      draws: () => (omitted === 'detail' || !lawnShown ? fading : fadingWithBlades),
      writes: ['depth'],
      reads: [nearestRead],
    }),
    screenPass('main', scene, {
      draws: () => (lawnShown ? mainDrawn : mainHigh),
      begin: () => cleared.hdr,
      writes: ['hdr', 'depth'],
      reads: [nearestRead],
    }),
    ...(fadeProbe
      ? [
          screenPass('least level', fadeProbe.min, {
            draws: () => fadeProbe.least,
            begin: () => ({ clear: ['probeMin'] }),
            writes: ['probeMin', 'depth'],
            reads: [nearestRead],
          }),
          screenPass('levels kept', fadeProbe.sum, {
            draws: () => fadeProbe.counts,
            begin: () => ({ clear: ['probeSum'] }),
            writes: ['probeSum', 'depth'],
            reads: [nearestRead],
          }),
        ]
      : []),
    // Falls list from the fluid alone, so they record between the land and the waterline that draws them
    { name: 'falls', when: undefined, writes: [], reads: [], record: (frame: Frame) => falls.record(frame) },
    screenPass('waterline', boxed, {
      draws: () => waves,
      before: underWaves,
      begin: () => cleared.waves,
      writes: ['waterline', 'boxes'],
      reads: [read(sea.beds, sampled.beds)],
    }),
    screenPass('sea', over, { draws: () => water, writes: ['lit'], reads: [read(sea.part, sampled.land)] }),
    screenPass('sea depth', level, { draws: () => surfaced, begin: () => kept, writes: ['depth'] }),
    screenPass('aloft', aloft, { draws: () => (effects.heavy ? heavyAirborne : airborne), begin: () => kept, writes: ['lit', 'depth'] }),
  ];
  /** Rebinds every sampling part to the screen's new textures after a resize */
  const refills = new Map(screenPasses.flatMap((row) => row.reads.map((sample) => [sample.part, sample.refill] as const)));
  refills.set(ringBehind, read(ringBehind, sampled.behind).refill);

  // Follows `aa.region`, which is the drawn world region while TAA is off
  const postRegion = {
    get width() {
      return aa.region.width;
    },
    get height() {
      return aa.region.height;
    },
  };
  // One level fewer on a phone's smaller screen spreads the glow as far
  const glow = own(bloom.create(root, { source: aa, region: postRegion, bright: moodOf.glowing, levels: PHONE ? 5 : 6 }));
  const adapted = own(exposure.create(root, { source: aa, region: postRegion, settings: moodOf.DAY_EXPOSURE }));
  /** Big charge flash from 0 to 1 */
  const whiteout = root.createUniform(d.f32);
  const mood = moodOf.create(root, blocks, glow, adapted);
  const final = own(
    finish.create(root, {
      format: surface.format,
      source: aa,
      region: postRegion,
      glow,
      exposure: adapted,
      // Inside a cloud its light veils the picture before the tone curve
      ...(banks
        ? {
            tone: tgpu
              .fn((color: d.v3f) => {
                'use gpu';
                return tone.neutral(banks.veil(color));
              })
              .pipe(day.sky.inject())
              .pipe(light.inject()),
          }
        : {}),
      grade: (color: d.v3f, uv: d.v2f) => {
        'use gpu';
        return std.mix(moodOf.grade(color, uv, mood.night.$), d.vec3f(1, 0.98, 0.94), whiteout.$);
      },
      settings: { vignette: 0.22, glowIntensity: 0.1 },
    }),
  );

  // Compilation starts items in order, so this last one fires once every other has started
  own({ initAsync: async () => options.asked?.() });
  const compiling = options.stats ? performance.now() : 0;
  await pipelines.compile(own, {
    onProgress: (share) => options.progress?.('shaders', share),
  });
  options.compiled?.();
  const compiled = options.stats ? performance.now() - compiling : 0;

  // Everything below compiles behind the first frames, editor laying first. Until a row is ready,
  // edits and moves wait, and blasts, falling leaves, the brush ring and Level's preview are skipped
  const blastSmoke = aloft.add(effects.dust);
  const plume = aloft.add(effects.plumes);
  const mushroom = aloft.add(effects.mushroom.renderer);
  const wind = overlay.add(effects.overlay);
  const ring = overlay.add(brushes.drawing);
  const ghost = overlay.add(brushes.ghost);
  /** Level's preview below the water in the main pass and above it in `aloft` */
  const shelfUnder = scene.add(brushes.shelf.under);
  const shelfOver = aloft.add(brushes.shelf.over);
  const plant = () => {
    if (leaves) return;
    const made = own(leavesOf.create(root, view, faces, terrain, time, restAt, gradients));
    leaves = made;
    // Without wind shedding, only bursts off cut crowns draw, while any may still be falling
    fallen = gated(aloft.add(made.drawing), () => leafy || made.active);
  };
  plant();

  /**
   * Prebuilt overlay draw lists: ring, ghost and wind. An empty overlay records no pass, so the
   * surface is not loaded and stored for nothing
   */
  const unseen: readonly passes.Drawn[] = [];
  let rushing: readonly passes.Drawn[] = [];
  const ringed: readonly passes.Drawn[] = [ring];
  const ghosted: readonly passes.Drawn[] = [ghost, ring];
  let ringedInWind: readonly passes.Drawn[] = ringed;
  let ghostedInWind: readonly passes.Drawn[] = ghosted;
  /** Rebuilds the draw lists when a row settles or the preset changes, never inside a frame */
  const regroup = () => {
    const previewing = rows.preview.ready;
    const sky = parts[parts.length - 1]!.drawn;
    if (previewing && !sky.includes(shelfUnder)) {
      sky.push(shelfUnder);
      regroupMain();
    }
    const shown = [...(previewing ? [shelfOver] : []), ...floating, ...(fallen && rows.leaves.ready ? [fallen] : [])];
    airborne = shown;
    heavyAirborne = [...shown, mushroom, plume, blastSmoke];
    rushing = rows.heavy.ready ? [wind] : [];
    ringedInWind = [...rushing, ...ringed];
    ghostedInWind = [...rushing, ...ghosted];
  };
  for (const each of [rows.preview, rows.heavy, rows.leaves]) each.settled.then(regroup, () => {});

  const gate = Promise.resolve(options.after);
  const fall = () => {
    const [made, drawn] = [leaves, fallen];
    return made && drawn ? rows.leaves.start(() => gate.then(() => pipelines.compile([made, drawn]))) : Promise.resolve();
  };

  // The multi-bounce GI solver is created and compiled the first time it is enabled
  let giGoal = options.gi === 'multi' && terrain.giFields.allocated ? 1 : 0;
  let giBlend = 0;
  let giSolver: giOf.GiSolver | undefined;
  const startGi = () => {
    if (!terrain.giFields.allocated) return Promise.resolve();
    if (!giSolver) {
      giSolver = own(
        giOf.createSolver(root, {
          fields: terrain.giFields,
          where: terrain.where,
          origins: terrain.origins,
          floorOf: () => terrain.floor,
          voxelAt: terrain.voxelAt,
          clearTo: terrain.clearTo,
          clearTintTo: terrain.clearTintTo,
          roofs: terrain.roofs,
          view,
          light,
          weather: sheet.weather,
          lamps,
          pointSun,
        }),
      );
      const preset = STAIN_PRESETS[stainIndex]!;
      giSolver.setStain(preset.rgb[0], preset.rgb[1], preset.rgb[2], preset.prism);
    }
    return rows.gi.start(() => gate.then(() => giSolver!.initAsync()));
  };

  void gate.then(() => {
    void terrain.later();
    void rows.far.start(() => Promise.all([fluid.later(), falls.later()]));
    // The heavy row waits on leaves and GI so every active row is in once it settles; a failure
    // fails only its own row
    const falling = fall();
    const bouncing = giGoal > 0 ? startGi() : Promise.resolve();
    void effects.later([mushroom, plume, blastSmoke, wind, { initAsync: () => falling }, { initAsync: () => bouncing }]);
    void rows.preview.start(() => Promise.all([ring.initAsync(), ghost.initAsync(), shelfUnder.initAsync(), shelfOver.initAsync()]));
    void rows.fill.start(() => brushes.initFill());
  });

  const spawn = options.place ?? (benched ? recipesOf.BENCH_SPAWN : SPAWN);
  player.position.splice(0, 3, ...spawn.position);
  player.face(spawn.yaw, spawn.pitch);
  /** Whether the first ready frame has placed the player on the ground under the spawn */
  let started = options.place !== undefined;

  /** No gameplay time passes until the session is playable */
  let playable = options.after === undefined;
  void gate.then(() => (playable = true));
  const clock = { time: 0, dt: 0 };
  const frozen = { water: false, hour: false };
  /** Time-of-day speed multiplier */
  let pace = 1;
  const paused = (frame: Frame): Frame => Object.create(frame, { dt: { value: 0 } });
  /** Simulation frame: clamped to `CATCHUP` and zero until playable */
  const played = (frame: Frame): Frame => Object.create(frame, { dt: { value: playable ? Math.min(frame.dt, CATCHUP) : 0 } });
  const hastened = (frame: Frame): Frame => (pace === 1 ? frame : Object.create(frame, { dt: { value: frame.dt * pace } }));

  /** Volume centre override for shots taken from afar */
  let holding: readonly number[] | undefined;
  let bobbing = options.bob ?? true;
  let previewed = true;
  let levels = false;
  /** Forces a full relist of ring faces and far water on the next frame, for stale-list probes */
  let relisting = false;
  /** Counted with the light's jumps into `generation` */
  let settles = 0;
  let cpu = 0;
  /** Last terrain streaming activity, reported after a lost device */
  let streamed = { at: Number.NaN, moved: 0, stale: 0, scrolled: 0 };

  const camera = cameraOf.create(view);
  const { eye } = camera;
  const calm = [0, 0, 0] as const;
  let thermalSince = 0;

  const actions = actionsOf.create({
    blocks,
    terrain,
    trees,
    fluid,
    effects,
    motes,
    sources,
    lamps,
    sheet,
    player,
    brushes,
    eye,
    whiteout,
    solid,
    shed,
    timber,
    partClouds: (at, scale) => banks?.blast(at, scale),
    tell: (words) => options.tell?.(words),
    refused,
    answered,
  });
  const forgetEdits = (deltas: readonly Delta[]) => {
    actions.took(deltas);
    for (const delta of deltas) {
      const box = boxOf(delta);
      air.forget(box, delta.revision);
      wisps.forget(box, delta.revision);
      stilts.forget(box, delta.revision);
    }
  };

  function recordFrame(frame: Frame) {
    const play = played(frame);
    const { dt } = play;
    clock.dt = dt;
    clock.time += dt;
    // Flight needs only the terrain's read-back land, so it can start before the blocks
    if (!blocks.ready && player.flying) player.update(dt);
    if (blocks.ready) {
      if (!started) {
        const [x, , z] = player.position.map(Math.floor) as [number, number, number];
        player.position[1] = blocks.ground(x, z);
      }
      started = true;
      player.update(dt);
    }
    actions.update(dt, blocks.ready);
    charges.update(actions.charges, dt);
    changes.take(forgetEdits);

    const caught = lights.updateWisps(dt, frame.time, player);
    const { aim, gliding, velocity } = player;
    const placeable = aim.found && !brushes.on && !player.overlaps(aim.x + aim.nx, aim.y + aim.ny, aim.z + aim.nz);
    aimed?.aim(aim, placeable);
    time.write(frame.time);
    // Advance the shared level dither only while TAA blends it away
    if (aa.enabled) showing.frame = (showing.frame + 1) % 64;

    scaling.update(frame, player.flying, velocity);
    if (screen.fit()) for (const refill of refills.values()) refill();
    camera.place(player);
    actions.shake(eye, frame.time, frame.dt);
    if (bobbing) camera.bob(player);
    camera.aim(player, caught !== undefined, frame.dt);
    camera.project(terrain.heightAt(eye[0], eye[2]), surface.width / surface.height);

    if (brushes.on) brushes.show(eye, camera.direction, surface.width, surface.height);
    brushes.settle(dt);
    lights.updateTorches(dt, frame.time, player.position, eye, camera.direction, actions.selected === Kind.lamp && !brushes.on);

    const playerEye = player.eye;
    const dark = day.dark;
    stilts.daylight(dark);
    stilts.update(dt, playerEye, camera.viewProjection);
    bodies.update(dt, playerEye);

    const { width, height } = screen.regions.hdr;
    const { near } = camera;
    showing.drawn[0] = width;
    showing.drawn[1] = height;
    // Measured at the preset's size so pixel-based LOD switches don't move when the world draws smaller
    showing.focal = height / scaling.world / 2 / Math.tan(camera.fov / 2);
    showing.world = scaling.world;
    showing.resolved = width / scaling.resolve.width;
    showing.depths[0] = -near / (cameraOf.FAR - near);
    showing.depths[1] = (-near * cameraOf.FAR) / (cameraOf.FAR - near);

    effects.trail(eye, gliding ? velocity : calm, player.surge);
    // Daytime motes show gliders where thermals rise
    if ((gliding || eye[1] > SEA + 28) && day.night < 0.7) {
      thermalSince += dt;
      if (thermalSince >= 0.24) {
        thermalSince = 0;
        let emitted = 0;
        for (const column of air.thermals(eye[0], eye[2])) {
          if (Math.hypot(column.x - eye[0], column.z - eye[2]) > 240) break;
          const bandY = Math.min(column.top - 20, Math.max(column.base + 18, eye[1] - 12));
          effects.thermal([column.x, bandY, column.z], column.rise);
          if (++emitted >= 3) break;
        }
      }
    }
    birds.update(dt, eye[0], eye[2]);

    // The picture's GPU time starts before the frame's first work
    const begins = scaling.pictureBegins();
    if (begins) frame.encoder.beginComputePass({ timestampWrites: begins }).end();
    effects.record(play, player.position, eye, dark);
    day.update(frozen.hour ? paused(frame) : hastened(play));
    mood.update(eye, day);
    actions.spray(dt);
    lamps.flush();
    actions.work(frame.dt);
    timber.update(dt);
    // Before the terrain fills its sky without a tree felled this frame
    timber.record(frame);
    // After the edits, so a felled tree's cells and the chunks, splinters and leaves they break into swap on one frame
    motes.record(play);
    if (rows.leaves.ready) leaves?.record(play, leafy);
    glassChanges.take(glass.take);

    const centre = holding ?? eye;
    let { stale, moved, wet, strips, edited, patched, scrolled, touched, burnt } = terrain.record(
      frame,
      centre[0]!,
      centre[1]!,
      centre[2]!,
    );
    trees.record(frame);
    if (relisting) {
      relisting = false;
      const rings = ((1 << terrainOf.LEVELS) - 1) << 1;
      [stale, wet, scrolled] = [stale | rings, wet | rings, 0];
      strips = new Uint32Array(terrainOf.LEVELS).fill(2 ** (terrainOf.SPAN / terrainOf.STRIP) - 1);
    }
    if (moved || stale || scrolled) streamed = { at: performance.now(), moved, stale, scrolled };
    fluid.record(frozen.water ? paused(frame) : play, player.position[0]!, player.position[1]!, player.position[2]!);
    faces.record(frame, stale, scrolled, wet, eye[0], eye[1], eye[2], touched);
    caustics.record(frame);
    stands.record(frame, eye[0], eye[2]);
    sea.record(frame, wet, moved, eye, strips);

    const bodiesNear =
      stilts.stilts.some((stilt, i) => stilts.shown(i) && Math.hypot(stilt.x - eye[0], stilt.z - eye[2]) < shadowOf.AROUND * 1.5) ||
      timber.near(eye[0], eye[2], shadowOf.AROUND * 1.5);
    // Burns change shadow-casting trees and the heights of crown-only levels
    const refilled = ((moved | (moved << 1)) & ((1 << terrainOf.LEVELS) - 1)) | (burnt & terrainOf.CROWNED) | (stale & 1);
    sheet.record(frame, eye, frame.time);
    const generation = settles + day.jumps;
    banks?.record(frame, day.towards, eye, generation, dt);
    shadow.record(
      frame,
      day.hour,
      towardsAt,
      still,
      moving,
      bodiesNear,
      refilled,
      (moved & 0b11) !== 0 || (stale & 0b111) !== 0 || patched || (burnt & 0b111) !== 0,
      edited,
      generation,
    );
    day.record(frame, generation);
    if (giGoal > 0 && rows.gi.ready && giSolver) {
      showing.giFrom = giSolver.record(frame, generation, terrain.raised, glass.stained > 0);
      giBlend = Math.min(1, giBlend + (frame.dt > 0 ? frame.dt / 0.8 : 0.05));
    } else if (giBlend > 0) {
      giBlend = Math.max(0, giBlend - (frame.dt > 0 ? frame.dt / 0.35 : 0.1));
      if (giBlend === 0) giSolver?.reset();
    }
    showing.gi = giBlend;
    showing.flags = glass.stained > 0 ? 1 : 0;
    shown.patch(showing);

    // High over the land the nearest blade is too small to see, so the lawn is neither listed nor drawn
    const highest = terrain.highestWithin(0, eye[0], eye[2], grassOf.OUTER);
    lawnShown = highest === undefined || eye[1] - highest <= LAWN_CLEAR;
    if (lawnShown && mainDrawn.includes(blades[0]!)) grass.record(frame);
    for (const row of screenPasses) if (row.when?.() ?? true) row.record(frame);

    aa.record(frame);
    glow.record(frame);
    adapted.record(frame);
    // GPU time ends with the overlay, or with the finish when the overlay has nothing to draw and
    // records no pass
    const brushing = brushes.on && previewed && rows.preview.ready;
    const windy = effects.windy;
    let overlaid = windy ? rushing : unseen;
    if (brushing && brushes.ghostShows) overlaid = windy ? ghostedInWind : ghosted;
    else if (brushing && brushes.target.found) overlaid = windy ? ringedInWind : ringed;
    const ends = scaling.pictureEnds();
    final.record(frame, surface.view(frame), ends && overlaid.length === 0 ? { timestampWrites: ends } : undefined);
    if ((brushes.on && (rows.preview.ready || rows.fill.ready)) || (brushes.needsFillFrame && rows.fill.ready)) brushes.record(frame);
    if (overlaid.length > 0) overlay.record(frame, overlaid, ends ? { ...kept, timestampWrites: ends } : kept);
    scaling.capture(frame);
  }

  return {
    /** Followed by the picture and the shadow cascades */
    view,
    leaves,
    player,
    blocks,
    /** For tests that read the picture before TAA */
    screen,
    /** Recording order with each pass's written and sampled targets, for tests */
    screenPasses: screenPasses.map(({ name, writes, reads }) => ({ name, writes, reads: reads.map(({ part, from }) => ({ part, from })) })),
    stilts,
    terrain,
    trees,
    fluid,
    sea,
    faces,
    effects,
    /** Felled trees toppling whole, and the bark and wood chunks they break into */
    timber,
    day,
    shadow,
    wisps,
    /** Present only when `clouds` is on */
    banks,
    brushes,
    rows,
    frozen: frozen as Readonly<typeof frozen>,
    /** Advances by at most `CATCHUP` per frame */
    clock: clock as Readonly<typeof clock>,

    /** Batched with the frame's other puts into one edit once the water admits it */
    put: actions.put,
    charges: actions.charges,
    bursts: actions.bursts,
    setOffBig: actions.setOffBig,
    blast: actions.blast,
    get selected() {
      return actions.selected;
    },
    select: actions.select,
    /** Resolves a verb at an aim, or returns nothing and tells the player why when refused */
    command: actions.command,
    /** Resolves and applies a verb at the player's current aim */
    use: actions.use,
    /** Replays a resolved command without re-aiming; returns false for refusals and empty undo or redo */
    apply: actions.apply,
    get wells() {
      const { wells, pouring } = sources.counts;
      return { standing: wells, pouring };
    },

    get stain() {
      return stainIndex;
    },
    /** Applies to both glass rendering and multi-bounce GI; the index wraps */
    setStain(index: number) {
      stainIndex = ((index % STAIN_PRESETS.length) + STAIN_PRESETS.length) % STAIN_PRESETS.length;
      const preset = STAIN_PRESETS[stainIndex]!;
      showing.stain[0] = preset.rgb[0];
      showing.stain[1] = preset.rgb[1];
      showing.stain[2] = preset.rgb[2];
      showing.stain[3] = preset.prism;
      giSolver?.setStain(preset.rgb[0], preset.rgb[1], preset.rgb[2], preset.prism);
      return preset;
    },
    get metal() {
      return metalIndex;
    },
    /** The index wraps */
    setMetal(index: number) {
      metalIndex = ((index % METAL_PRESETS.length) + METAL_PRESETS.length) % METAL_PRESETS.length;
      const preset = METAL_PRESETS[metalIndex]!;
      showing.metal[0] = preset.rgb[0];
      showing.metal[1] = preset.rgb[1];
      showing.metal[2] = preset.rgb[2];
      showing.metal[3] = preset.rough;
      return preset;
    },

    /** Centres the volume on a point instead of the eye; `undefined` follows the eye again */
    holdAt(point: readonly number[] | undefined) {
      holding = point && [...point];
    },
    /** Returns whether the water is now frozen */
    freezeWater() {
      return (frozen.water = !frozen.water);
    },
    /** Returns whether the hour is now frozen */
    freezeHour() {
      return (frozen.hour = !frozen.hour);
    },
    /** Time-of-day speed multiplier, at least 1 */
    get pace() {
      return pace;
    },
    set pace(value: number) {
      pace = Math.max(1, value);
    },
    get bob() {
      return bobbing;
    },
    set bob(value: boolean) {
      bobbing = value;
    },
    /** Brush ring and ghost visibility; recordings hide them */
    get preview() {
      return previewed;
    },
    set preview(value: boolean) {
      previewed = value;
    },

    /**
     * Toggles between the preset and full size without sharpening or reactive history (or `UPSCALE`
     * for a native preset). Returns the per-side downscale, 1 at full size
     */
    toggleUpscale() {
      return scaling.toggleUpscale(aa);
    },
    /** Resolves once leaves have compiled if the preset needs them; `clouds` keeps the load's choice */
    async setQuality(preset: Preset) {
      scaling.setPreset(preset, aa);
      showing.twigs = preset.without?.includes('twigs') ? 0 : 1;
      leafy = !preset.without?.includes('leaves');
      await fall();
      regroup();
    },
    setWorld(share: number) {
      scaling.setWorld(share);
    },
    /** Compiles the solver the first time `'multi'` is enabled */
    async setGi(mode: 'standard' | 'multi') {
      if (mode === 'multi' && terrain.giFields.allocated) {
        giGoal = 1;
        await startGi();
      } else {
        giGoal = 0;
      }
    },
    /** `undefined` turns the budget off; timing is created on first use */
    setBudget(ms: number | undefined) {
      scaling.setBudget(ms);
    },
    /** Drops smoothed frame intervals after the tab was hidden */
    resetTiming() {
      scaling.resetTiming();
    },
    /** Used by interval-based dynamic resolution without `timestamp-query` */
    setFps(fps: number) {
      scaling.setFps(fps);
    },
    /** Returns whether TAA is now on */
    toggleSmooth() {
      aa.enable(!aa.enabled);
      return aa.enabled;
    },
    /** Holds exposure for matched shots; `undefined` adapts again */
    expose(value: number | undefined) {
      mood.expose(value);
    },
    /** Bumps on each `settle` and light jump; history-keeping fields drop their history when it changes */
    get generation() {
      return settles + day.jumps;
    },
    /** Drops TAA and exposure history after a jump in place or hour */
    settle() {
      settles++;
      aa.reset();
      adapted.reset();
    },

    /** Debug view tinting each level */
    toggleLevels() {
      levels = !levels;
      showing.levels = levels ? 1 : 0;
    },
    /** Debug view showing only the finer or coarser level in each fade band */
    showBands(side?: 'finer' | 'coarser') {
      levels = false;
      showing.levels = side === 'finer' ? 2 : side === 'coarser' ? 3 : 0;
    },
    capture(mode?: facesOf.Capture) {
      levels = false;
      showing.levels = mode ? facesOf.CAPTURES[mode] : 0;
    },
    /** Relists every ring's faces and the far water from the current maps next frame */
    relist() {
      relisting = true;
    },
    parts: parts.map((part) => part.name),
    /** Omits a main-pass part from every frame so measures can time without it; no name restores all */
    omitPart(name?: string) {
      if (name !== undefined && !parts.some((part) => part.name === name)) throw new Error(`No part of the main pass is called ${name}`);
      omitted = name;
      regroupMain();
    },
    /** For binding-limit tests */
    get giPipeline() {
      return giSolver?.pipeline;
    },
    /** Latest ping-pong radiance field, for GPU tests */
    get giLatest() {
      return showing.giFrom as 0 | 1;
    },
    get mirrorError() {
      return terrain.mirrorError;
    },
    /** Short streaming and pending-work summary for lost-device records */
    doing: () => ({
      streaming: `moved ${streamed.moved.toString(2)}, stale ${streamed.stale.toString(2)}, scrolled ${streamed.scrolled} ${((performance.now() - streamed.at) / 1000).toFixed(1)} s ago`,
      busy: actions.busy,
    }),
    /** HUD and record numbers; `capacity` holds each list's last read-back room */
    stats: () => ({
      compiled,
      cpu,
      faces: faces.counts,
      lost: faces.lost,
      capacity: { faces: faces.capacity, falls: falls.counts, clouds: banks?.capacity },
      cache: editor?.cached,
      budgeted: scaling.budgeted,
      falls: { ...falls.counts, awake: fluid.pooled.awake },
    }),

    frame: options.stats
      ? (frame: Frame) => {
          const began = performance.now();
          recordFrame(frame);
          cpu += (performance.now() - began - cpu) * 0.05;
        }
      : recordFrame,
    destroy: own.destroy,
  };
}

export type Scene = Awaited<ReturnType<typeof createScene>>;
