import type { Frame } from '@typegpu/kit';
import * as web from '@typegpu/kit/web';
import type { TgpuRoot } from 'typegpu';
import { NAME } from './app/name.ts';
import { brackenPictures } from './render/bracken.ts';
import type { Snapshot } from './world/bricks.ts';
import { barky, Kind, laidOf, leafy } from './world/cells.ts';
import * as hintsOf from './app/hints.ts';
import * as gpu from './app/gpu.ts';
import * as optionsOf from './app/options.ts';
import { PHONE, VIEW, VIEW_MAX, VIEWS, WATER, WATER_MAX, WATER_STEPS } from './app/reach.ts';
import * as rowsOf from './app/rows.ts';
import { ALL_KINDS, kindName, PALETTES, patterns, type PaletteKind } from './app/cubes.ts';
import type { Loading } from './app/loading.ts';
import { paced } from './app/pace.ts';
import { createScene, type Scene, QUALITY, type Verb } from './app/scene.ts';
import { dev, flag, flagged, remember } from './app/dev.ts';
import * as sessionOf from './app/session.ts';
import { BRUSH_NAMES, inverseOf, toolOf } from './tools/tools.ts';
import * as touchOf from './app/touch.ts';
import * as wheelOf from './app/wheel.ts';
import * as uiOf from './app/ui.ts';

const MOVES = ['KeyW', 'KeyA', 'KeyS', 'KeyD', 'Space', 'ShiftLeft', 'ShiftRight', 'AltLeft', 'AltRight'];
/** What the hints taught so far, kept between visits. */
const SAVED = 'miplands.hints';
/** The hours of the evening, when skipping to the morning is offered. */
const DUSK = [18, 20.5] as const;
/** The hour a day begins. */
const DAWN = 6;
/** The hour a visit starts at: the afternoon, with golden hour some seven minutes in. */
const ARRIVAL = 14;

type Brushes = Scene['brushes'];

/**
 * What a world built again after a lost device keeps of the last: where the player stood and
 * faced, how they moved, the hour and its pace, the block and the brush in hand, the wisps
 * caught, and the committed block edits. The water starts fresh.
 */
interface Kept {
  readonly place: { readonly position: readonly [number, number, number]; readonly yaw: number; readonly pitch: number };
  readonly flying: boolean;
  readonly pace: number;
  readonly hour: number;
  readonly hastened: number;
  readonly kind: number;
  readonly brush: { readonly on: boolean; readonly name: string; readonly radius: number; readonly strength: number };
  readonly caught: readonly string[];
  readonly edits: Snapshot;
}

/** The world in play as the page's controls reach it, while one is attached. */
interface Attached {
  readonly scene: Scene;
  /** The session's record, kept from the load under the developer switch. */
  readonly recorder: sessionOf.Recorder | undefined;
  /** Chooses a block, as a tapped cube or the number keys do. */
  choose(kind: number): void;
  /** Switches between the Land and Studio block palettes. */
  palette(index?: number): void;
  /** Switches the live stained-glass cathedral jewel tint. */
  stain(index: number): void;
  /** Switches the live Studio metal alloy finish (`Gold` / `Iron` / `Chrome` / `Copper`). */
  metal(index: number): void;
  /** Takes a brush, by its key or its tile. */
  pick(brush: string): void;
  /** Sets flight's pace, which a thumb slides. */
  pace(to: number): void;
  /** Goes back into play at a desk, as a click beside the book does. */
  resume(): void;
  /** Lets go of everything held, a stroke, keys, the stick and the pointer, as the book opens. */
  release(): void;
  /** Names the tool in hand over the bar. */
  held(): void;
  /** Repeats held block dig/place presses cleanly outside brush mode. */
  tickHeld(): void;
}

/** What a key does as it goes down, from the keyboard or a thumb. */
interface Binding {
  /** Acts outside play too, as on the start screen. */
  readonly idle?: boolean;
  /** Acts only under the developer switch. */
  readonly dev?: boolean;
  /** Acts only while brushes are on. */
  readonly brushes?: boolean;
  /** What a recording and the stop screen note it as. */
  readonly act?: sessionOf.Toggle;
  /** The verb the hints count it as, unless `run` says it did nothing. */
  readonly verb?: hintsOf.Verb;
  /** Does it, with Shift held or not; false when nothing was done. */
  readonly run?: (shift: boolean) => boolean | void;
}

/** How many times smaller per side the world is drawn than shown. */
const smallerOf = (preset: (typeof QUALITY)[keyof typeof QUALITY]) => preset.upscale / ('share' in preset ? preset.share : 1);

const clockOf = (hour: number) => `${String(Math.floor(hour)).padStart(2, '0')}:${String(Math.floor((hour % 1) * 60)).padStart(2, '0')}`;

/** The first button's word where the brush's state changes it: Level's once sampled, Grade's as its ends are set. */
function firstOf({ brush, pad, grade }: Brushes) {
  if (brush === 'level') return pad.level !== undefined ? { word: 'Level', icon: 'heap' } : undefined;
  if (brush !== 'grade') return undefined;
  return grade.end ? { word: 'Grade', icon: 'heap' } : grade.start ? { word: 'End', icon: 'heap' } : undefined;
}

/** What the fill would do where the eye lands, in words; for the other brushes their size, and the strength of those it changes. */
function brushWords(brushes: Brushes, touching: boolean) {
  if (brushes.brush === 'level') {
    const { is, reason, level, lake, cut, fill } = brushes.pad;
    const size = `size ${brushes.radius}`;
    if (is === 'none') return 'No land in reach';
    if (is === 'aiming') return `${size} · ${touching ? 'Pick' : 'Click'} to set height`;
    const at = `${lake ? 'Lakebed · ' : ''}height ${level} · ${size}`;
    if (is === 'ready') return `${at} · cut ${cut} fill ${fill} · ${touching ? 'Tap or hold Level' : 'Click or hold to level · Right-click to resample'}`;
    return `${at} · ${is === 'pending' ? 'Wait for the land' : reason}`;
  }
  if (brushes.brush === 'grade') {
    const { is, reason, rise, run, cut, fill, steep } = brushes.grade;
    const size = `size ${brushes.radius}`;
    if (is === 'none') return 'No land in reach';
    if (is === 'start') return `${size} · ${touching ? 'Start' : 'Click'} to set the start`;
    const slope = `rise ${rise} / run ${run} · ${size}`;
    if (is === 'end') return `${slope} · ${reason ?? `${touching ? 'End' : 'Click'} to set the end`}`;
    if (is === 'ready') return `${slope} · cut ${cut} fill ${fill}${steep ? ` · ${steep} steep` : ''} · ${touching ? 'Grade' : 'Click'} to grade`;
    return `${slope} · ${is === 'pending' ? 'Wait for the land' : reason}`;
  }
  if (brushes.brush !== 'fill') return `size ${Math.round(brushes.radius)} · strength ${Math.round(brushes.strength * 100)}%`;
  const { found, level, columns, status } = brushes.aimed;
  if (!found) return 'No land in reach';
  return columns ? `Level ${level} · ${columns.toLocaleString('en')} ${columns === 1 ? 'column' : 'columns'}` : status;
}

/** What the address asks of the visit. */
function addressed() {
  /**
   * With `?profile`: the GPU debug panel, a 2560 by 1440 picture, or as `?profile=3456x2234` gives,
   * the stage on `window.miplands`, and `window.miplandsTime()`, which times the frame and the main pass's
   * parts in the views `measure.ts` names and resolves with the lines it measured.
   */
  const profiling = flagged('profile');
  /** With `?quality=low`, `medium`, `high` or `max`: that graphics preset, drawn at its own size while profiling too. */
  const named = flag('quality');
  const preset = named !== null && Object.hasOwn(QUALITY, named) ? (named as keyof typeof QUALITY) : undefined;
  const [width = 2560, height = 1440] = (flag('profile') || '2560x1440').split('x').map(Number);
  /**
   * With `?resolve=85`, a world drawn smaller resolves to 85% of the screen per side, which the
   * finish scales up; on a phone, whose small screen hides it, to 80% unless profiling.
   */
  const resolvedPercent = Number(flag('resolve'));
  /** With `?world=90`, the world is drawn at 90% of the preset's size per side. */
  const worldPercent = Number(flag('world'));
  /** With `?budget=6`, the world is drawn smaller, down to half per side, while the picture's GPU time runs over 6 ms. */
  const budgetMs = Number(flag('budget'));
  /** The frames a second the loop may run, `?fps=30|60|max`. */
  const fpsAsked = flag('fps');
  /** Global illumination mode, `?gi=standard|multi`. */
  const giAsked = flag('gi');
  /**
   * The settings the address fixes for the visit, and while profiling every graphics setting, at
   * full size and every refresh unless asked, so timings hold.
   */
  const fixed: Partial<Record<optionsOf.Name, unknown>> = {
    quality: preset ?? (profiling ? 'max' : undefined),
    gi: giAsked === 'standard' || giAsked === 'multi' ? giAsked : profiling ? 'standard' : undefined,
    view: VIEWS.find((view) => view === Number(flag('view'))) ?? (profiling ? 1 : undefined),
    water: WATER_STEPS.find((water) => water === Number(flag('water'))) ?? (profiling ? 1 : undefined),
    fps: fpsAsked === 'max' ? 0 : Number(fpsAsked) > 0 ? Number(fpsAsked) : profiling ? 0 : undefined,
    world: worldPercent > 0 && worldPercent <= 100 ? worldPercent / 100 : profiling ? 1 : undefined,
    budget: budgetMs > 0 ? budgetMs : profiling ? 0 : undefined,
  };
  return {
    profiling,
    size: profiling ? { width, height } : undefined,
    stats: profiling || flagged('stats'),
    /** `?wheel` shows the last wheel event in the readout: whether it read as a mouse or a trackpad, and its deltas. */
    wheel: flagged('wheel'),
    resolved: resolvedPercent > 0 && resolvedPercent <= 100 ? resolvedPercent / 100 : PHONE && !profiling ? 0.8 : undefined,
    /** `?photo` starts the visit with the HUD hidden, for a recording, and needs no developer switch, whose chip would show. */
    photo: new URLSearchParams(location.search).has('photo'),
    fixed,
  };
}

/**
 * Boots the game on `adapter`, which the loading screen negotiated the reach with: the page's
 * HUD, settings and hints, and the device session that builds the world on each new device,
 * telling `loading` of each compile and of the world's first frame.
 */
export async function boot(loading: Loading, adapter: GPUAdapter) {
  // The loading cover lands a block for each compile
  const unobserve = gpu.observeCompiles(loading);
  /** Resolves once the page's side below is made, which each generation's world is built after. */
  const prepared = Promise.withResolvers<void>();
  prepared.promise.catch(() => {});
  let session: ReturnType<typeof gpu.begin> | undefined;
  try {
    await setup(loading, adapter, prepared, (started) => (session = started));
  } catch (error) {
    prepared.reject(error);
    unobserve();
    session?.stop();
    throw error;
  }
}

async function setup(loading: Loading, adapter: GPUAdapter, prepared: PromiseWithResolvers<void>, started: (session: ReturnType<typeof gpu.begin>) => void) {
  const canvas = document.querySelector('canvas')!;
  canvas.ariaLabel = `${NAME}, a world of blocks`;
  const readout = document.querySelector<HTMLElement>('#readout')!;
  const address = addressed();
  const { profiling, stats, fixed } = address;
  // The debug panel adds `timestamp-query` to the devices asked for after it installs, the first among them
  const debug = profiling ? (await import('@typegpu/kit/debug')).gpuDebug : undefined;
  const watching = debug?.install();
  watching?.start();
  if (debug) Object.assign(window, { miplandsDebug: watching, measureText: debug.measureText });
  // The first device is asked for while the patterns load; a lost one builds the world again under a new cover, and a stop takes the cover away
  // TAA keeps its history in half the bytes where the device can draw into `rg11b10ufloat`
  started(
    gpu.begin(
      adapter,
      ['indirect-first-instance', 'timestamp-query', 'rg11b10ufloat-renderable'],
      async (root, generation) => {
        await prepared.promise;
        if (generation.signal.aborted) return { destroy() {}, run: () => Promise.reject(new Error('destroyed')) };
        return host(root, generation);
      },
      {
        recovering: (lean) =>
          loading.show(
            lean
              ? 'The graphics stopped. Rebuilding in lower-memory mode…'
              : 'The graphics stopped. Rebuilding the world and terrain edits…',
          ),
        stalled: () => loading.stalled(),
        stopped: () => loading.stop(),
      },
    ),
  );
  /** Whether the page runs from the home screen, which fills the screen without asking. */
  const installed = matchMedia('(display-mode: fullscreen), (display-mode: standalone)').matches || (navigator as { standalone?: boolean }).standalone === true;
  /** The player's settings, the View distance and Water step as chosen: the page loads with them as far as the adapter's limits hold, `VIEW` and `WATER`. */
  const settings = optionsOf.load(fixed);
  remember();
  document.querySelector<HTMLElement>('#dev')!.hidden = !dev();
  let fps = settings.fps;
  let upscale = smallerOf(QUALITY[settings.quality]);
  readout.hidden = !stats;
  /** When each part of the load ended, in milliseconds since the navigation. */
  const load = stats ? { script: performance.now(), scene: 0, world: 0, mirror: 0 } : undefined;

  const timing = profiling ? await import('./app/measure.ts') : undefined;

  const patterned = await patterns();
  const blocks = brackenPictures(patterned);

  const keep = (saved: hintsOf.Saved) => {
    try {
      localStorage.setItem(SAVED, JSON.stringify(saved));
    } catch {
      // Unsaved, the hints start over on the next visit
    }
  };
  let hints = hintsOf.create(
    (() => {
      try {
        return JSON.parse(localStorage.getItem(SAVED) ?? '') as hintsOf.Saved;
      } catch {
        return undefined;
      }
    })(),
    keep,
  );
  const used = (verb: hintsOf.Verb) => hints.use(verb);

  /** The world in play, while one is attached, which the HUD, the settings and the hints reach. */
  let attached: Attached | undefined;
  const ui = uiOf.create(patterned, {
    choose: (kind) => attached?.choose(kind),
    palette: (index) => attached?.palette(index),
    stain: (index) => attached?.stain(index),
    metal: (index) => attached?.metal(index),
    pick: (brush) => attached?.pick(brush),
    pace: (to) => attached?.pace(to),
    opened: () => attached?.release(),
    // A click, a tap or H that closes the book is a gesture that may take the pointer back; Esc is not one
    closed: (gesture) => gesture && attached?.resume(),
  });
  ui.select(Kind.soil);
  if (address.photo) ui.bare();

  /** Whether play is by touch, the thumbs' controls then, and whether the view is in play. */
  let touching = false;
  let thumbs: ReturnType<typeof touchOf.create> | undefined;
  let playing = false;
  const portrait = matchMedia('(orientation: portrait)');
  /** Whether the phone stands upright, which the prompt to turn it covers. */
  const upright = () => touching && portrait.matches;
  /** Whether the glide has dived since the wings opened, for the hints. */
  let dived = false;
  /** The days begun and the hour last frame. */
  let days = 1;
  let dawned = Number.NaN;
  /** What the readout says of a recording, and until when. */
  let said = { words: '', until: 0 };
  /** The last wheel event, as `?wheel` tells it in the readout. */
  let wheeled = '';
  /** The frame times since the rate was last written. */
  let timed = { frames: 0, seconds: 0 };
  /** The last frames' times in milliseconds, for a record of a lost device. */
  const lately: number[] = [];
  /** The wheel's turns, which pick the hotbar's blocks, or size a brush, or with Shift set its strength. */
  const turns = wheelOf.create();
  const sizings = wheelOf.sizing();
  const strengths = wheelOf.sizing();
  let kept: Kept | undefined;

  /** Sizes the thumbs' buttons and puts the stick on its side, as the settings say. */
  const fit = () => {
    document.body.style.setProperty('--s', String(settings.buttons));
    thumbs?.setStickSide(settings.stick);
    ui.hand(settings.stick);
  };
  const options = optionsOf.create(
    ui.settings,
    patterned,
    settings,
    new Set((Object.keys(fixed) as optionsOf.Name[]).filter((name) => fixed[name] !== undefined)),
    { world: `${Math.round(settings.world * 100)}%`, budget: settings.budget ? `${settings.budget} ms` : 'Off', fps: settings.fps ? String(settings.fps) : 'Max' },
    { view: VIEW, water: WATER },
    (name) => {
      // Without a world, as one is built again, the next takes the settings as they are
      const world = attached?.scene;
      if (name === 'quality') {
        upscale = smallerOf(QUALITY[settings.quality]);
        return world?.setQuality(QUALITY[settings.quality]);
      }
      if (name === 'gi') return world?.setGi(settings.gi);
      if (name === 'water' && world) world.fluid.steps = Math.min(settings.water, WATER_MAX);
      if (name === 'fps') {
        fps = settings.fps;
        world?.setFps(fps);
      }
      if (name === 'world') world?.setWorld(settings.world);
      if (name === 'budget') world?.setBudget(settings.budget || undefined);
      if (name === 'bob' && world) world.bob = settings.bob;
      if (name === 'buttons' || name === 'stick') fit();
    },
    () => {
      try {
        localStorage.removeItem(SAVED);
      } catch {
        // The saved hints stay, and come back on the next visit
      }
      hints = hintsOf.create(undefined, keep);
    },
    { view: VIEW_MAX, water: WATER_MAX, ...(PHONE ? { gi: 'standard' as const } : {}) },
  );

  /** Hosts generation `generation`'s world on `root`, in the place and with the tool the last one kept. */
  function host(root: TgpuRoot, generation: gpu.Generation) {
    const lean = generation.lean;
    const preset = lean ? QUALITY.low : QUALITY[settings.quality];
    const world = lean ? Math.min(settings.world, 0.75) : settings.world;
    const resolved = lean ? Math.min(address.resolved ?? 1, 0.75) : address.resolved;
    gpu.tell({ quality: lean ? 'low' : settings.quality, view: VIEW, water: WATER, budget: settings.budget, world, ...(lean && { lean: 1 }) });
    /** Whether the world has told the session it is ready. */
    let readied = false;
    return web.host(
      createScene,
      {
        ...preset,
        lean,
        gi: lean || PHONE ? 'standard' : settings.gi,
        blocks,
        stats,
        resolved,
        world,
        budget: settings.budget || undefined,
        fps,
        bob: settings.bob,
        after: generation.playable,
        ...(kept && { place: kept.place }),
        asked: () => loading.asked(),
        compiled: () => loading.compiled(),
        tell: (words: string) => ui.tell(words),
        onMirrorFailure: (error: unknown) => generation.fail(error),
      },
      {
        canvas,
        schedule: paced(() => fps, root.device.queue),
        root,
        size: address.size,
        attach: (stage) => attach(stage, generation),
        onFrame({ scene, root }, frame) {
          if (scene.mirrorError) {
            generation.fail(scene.mirrorError);
            return;
          }
          if (!readied && scene.blocks.ready) {
            readied = true;
            generation.ready();
          }
          if (load) {
            if (load.world === 0) {
              load.world = -1;
              void root.device.queue.onSubmittedWorkDone().then(
                () => (load.world = performance.now()),
                () => {},
              );
            }
            if (load.mirror === 0 && scene.blocks.ready) load.mirror = performance.now();
          }
          everyFrame(scene, frame);
        },
        onError(error) {
          generation.fail(error);
          readout.hidden = false;
          readout.textContent = String(error);
        },
      },
    );
  }

  /** Connects the page's input, the HUD and the session's record to generation `generation`'s world, and takes back what the last one kept. */
  function attach(stage: web.Stage<Scene>, generation: gpu.Generation) {
    const { scene } = stage;
    const { brushes, player } = scene;
    scene.preview = !ui.bared;
    if (load) load.scene = performance.now();
    const recorder = dev() ? sessionOf.create(scene, { width: () => canvas.clientWidth, height: () => canvas.clientHeight, upscale: () => upscale }) : undefined;
    if (dev()) Object.assign(window, { miplands: stage });
    if (profiling && watching && timing) {
      Object.assign(window, { miplands: stage, miplandsLoad: load, miplandsTime: (options?: Parameters<typeof timing.timeViews>[2]) => timing.timeViews(scene, watching, options) });
    }
    const abort = new AbortController();
    const listen = { signal: abort.signal };
    const locked = () => document.pointerLockElement === canvas;
    /** Whether the keys act: the pointer locked at a desk, or always once touched. */
    const live = () => locked() || touching;

    // ?at=x,y,z,yaw,pitch starts the first visit there, flying; a world built again keeps its own place
    const at = (flag('at') ?? '').split(',').filter(Boolean).map(Number);
    if (!kept && at.length >= 3 && at.every(Number.isFinite)) {
      player.position.splice(0, 3, at[0]!, at[1]!, at[2]!);
      player.face(at[3] ?? 0, at[4] ?? 0);
      if (!player.flying) player.toggleFlying();
    }
    // A required capability that fails to compile stops the session; a lost device builds the world again
    rowsOf.watch(scene.rows, { stop: generation.fail, lose: generation.fail });
    gpu.watchGame(() => {
      const { budgeted } = scene.stats();
      return {
        place: player.position.map(Math.round).join(', '),
        moving: player.flying ? `flying at pace ${player.pace}, ${Math.round(player.speed)} cells/s` : player.gliding ? 'gliding' : player.swimming ? 'swimming' : 'on foot',
        scale: budgeted === undefined ? undefined : `${Math.round(budgeted * 100)}%`,
        frames: lately.join(' '),
        ...scene.doing(),
      };
    });
    // ?speed=N runs the hour N times faster from the start; [ and ] halve and double it
    scene.pace = Number(flag('speed') ?? 1) || 1;

    /** Desktop hold-to-dig / hold-to-place repeat timer while a mouse button stays down in block mode. */
    let heldBlock: { inverse: boolean; next: number } | undefined;
    const lift = () => {
      heldBlock = undefined;
      if (!brushes.stroking) return;
      brushes.lift();
      recorder?.command({ command: 'lift' });
    };
    /** Hides the HUD for a recording, the brush's ring and ghost with it, or shows them again: P at a desk, Hide or a two-finger tap by thumb. */
    const photo = () => {
      ui.bare();
      scene.preview = !ui.bared;
      thumbs?.setBare(ui.bared);
    };
    /** A brush's name as the HUD says it. */
    const named = (brush: string) => `${toolOf(brush).name} brush`;
    const held = () => ui.tool(brushes.on ? brushes.brush : undefined, brushes.on ? brushWords(brushes, touching) : '');
    const pick = (brush: string) => {
      if (!brushes.on || brushes.brush === brush) return;
      lift();
      ui.tell(named(brushes.choose(brush)));
      held();
    };
    const pace = (to: number) => {
      player.setPace(to);
      used('speed');
    };
    const choose = (kind: number) => {
      recorder?.select(kind);
      scene.select(kind);
      ui.select(kind);
    };
    /** Does a verb where the player aims and records it, and says whether the world accepted it. */
    const give = (verb: Verb, power?: number) => {
      gpu.did(verb);
      const done = scene.use(verb, power);
      if (done) recorder?.command(done);
      return !!done;
    };
    /** Digs, or places with `inverse`, or starts a brush stroke, the brush's second with `inverse`; false for a stroke, which a held press does not repeat. */
    const use = (inverse: boolean) => {
      if (brushes.on) {
        gpu.did('brush');
        const said = brushes.press(inverseOf(brushes.brush, inverse));
        if (said) ui.tell(said);
        held();
        return false;
      }
      // Only a dig or a place the world accepted counts as tried
      if (give(inverse ? 'place' : 'dig')) used(inverse ? 'place' : 'dig');
      return true;
    };

    /** When `G` went down, so holding `G` charges a farther bomb throw and releasing throws it. */
    let throwHeldAt = 0;
    const releaseThrow = () => {
      if (!throwHeldAt) return;
      const heldMs = performance.now() - throwHeldAt;
      throwHeldAt = 0;
      if (!live()) return;
      const power = heldMs < 110 ? 0 : Math.min(1, (heldMs - 110) / 550);
      if (give('throw', power)) used('charge');
    };
    let activePalette = 0;
    const activeKinds = () => PALETTES[activePalette]!.kinds;
    const setStain = (index: number) => {
      const preset = scene.setStain(index);
      ui.stain(scene.stain);
      ui.tell(`${preset.name} stained glass`);
    };
    const setMetal = (index: number) => {
      const preset = scene.setMetal(index);
      ui.metal(scene.metal);
      ui.tell(`${preset.name} block`);
    };
    const setPalette = (index?: number) => {
      if (brushes.on) return;
      const oldSlot = Math.max(0, (activeKinds() as readonly number[]).indexOf(scene.selected));
      const next = index === undefined ? (activePalette + 1) % PALETTES.length : ((index % PALETTES.length) + PALETTES.length) % PALETTES.length;
      if (next === activePalette) return;
      activePalette = next;
      ui.palette(activePalette);
      choose(activeKinds()[oldSlot]!);
      ui.tell(`${PALETTES[activePalette]!.name} blocks`);
    };
    const pressPalette = (shift: boolean) => {
      if (brushes.on) return;
      if (shift && scene.selected === Kind.stained) {
        setStain(scene.stain + 1);
        return;
      }
      if (shift && scene.selected === Kind.gold) {
        setMetal(scene.metal + 1);
        return;
      }
      setPalette();
    };
    /** Picks the hotbar block closest to the aimed cell (`Q` or middle-click). */
    const pickAimed = () => {
      if (brushes.on || !player.aim.found) return;
      const got = scene.blocks.get(player.aim.x, player.aim.y, player.aim.z);
      let picked: number | undefined = (ALL_KINDS as readonly number[]).includes(got) ? got : undefined;
      if (picked === undefined) {
        if (barky(got)) picked = Kind.wood;
        else if (leafy(got)) picked = Kind.leaf;
        else if (got === Kind.moss) picked = Kind.grass;
        else if (got === Kind.podzol || got === Kind.coarse) picked = Kind.soil;
        else if (got === Kind.ash || got === Kind.gravel || got === Kind.bedrock) picked = Kind.stone;
      }
      if (picked === undefined) return;
      if (!(activeKinds() as readonly number[]).includes(picked)) {
        const other = PALETTES.findIndex((p) => (p.kinds as readonly number[]).includes(picked!));
        if (other >= 0) {
          activePalette = other;
          ui.palette(activePalette);
        }
      }
      choose(picked);
      const label = kindName(picked);
      if (label) ui.tell(label[0]!.toUpperCase() + label.slice(1));
    };
    /** Slows or speeds flight. */
    const fly = (by: number) => () => {
      if (player.flying) pace(player.pace + by);
    };
    /** Slows or hastens the hour, up to 64 times. */
    const hasten = (by: number) => () => {
      scene.pace = Math.min(64, scene.pace * by);
      ui.tell(scene.pace === 1 ? 'Time at its own pace' : `Time ×${scene.pace}`);
    };
    /** Sizes the brush; with Shift sets its strength, the smaller step going round from the weakest to full. */
    const size = (by: number) => (shift: boolean) => {
      brushes.turn(by, shift ? 'strength' : 'radius', shift && by < 0);
      held();
    };
    const walk: Binding = { verb: 'walk' };
    const keys: Partial<Record<string, Binding>> = {
      // The book's pages, the HUD's hiding and a recording answer outside play; Esc opens the settings from the start screen too, and in play the browser also lets go of the pointer
      KeyH: { idle: true, run: () => ui.book(true, 'ways') },
      Escape: { idle: true, run: () => ui.book(true, 'graphics') },
      KeyP: { idle: true, run: photo },
      KeyO: {
        idle: true,
        run: () => {
          if (recorder) said = { words: recorder.toggle(), until: performance.now() + 4000 };
        },
      },
      KeyW: walk,
      KeyA: walk,
      KeyS: walk,
      KeyD: walk,
      Minus: { run: fly(-1) },
      Equal: { run: fly(1) },
      KeyF: { act: 'toggleFlying', run: () => void player.toggleFlying() },
      KeyT: { act: 'skip', verb: 'hour', run: () => ui.tell(scene.day.skip()) },
      KeyG: {
        verb: 'charge',
        run: () => {
          if (touching) return give('throw');
          throwHeldAt = performance.now();
          return false;
        },
      },
      KeyB: { verb: 'set', run: () => give('set') },
      KeyM: { verb: 'big', run: () => give('big') },
      KeyC: { run: pressPalette },
      KeyQ: { run: pickAimed },
      // The hints count turning the brushes on
      Tab: {
        act: 'toggleBrushes',
        verb: 'brushes',
        run: () => {
          lift();
          const on = brushes.toggle();
          ui.tell(on ? named(brushes.brush) : 'Blocks');
          held();
          return on;
        },
      },
      // Takes the water brush, and from it the fill
      KeyR: {
        verb: 'water',
        run: () => {
          lift();
          if (!brushes.on) {
            recorder?.act('toggleBrushes');
            brushes.toggle();
          }
          ui.tell(named(brushes.choose(brushes.brush === 'water' ? 'fill' : 'water')));
          held();
        },
      },
      KeyX: {
        brushes: true,
        run: () => {
          lift();
          ui.tell(named(brushes.cycle()));
          held();
        },
      },
      // Undo takes back land strokes only, and says so, never a pour
      KeyZ: {
        brushes: true,
        run: (shift) => {
          lift();
          const done = shift ? brushes.redo() : brushes.undo();
          if (done) recorder?.command({ command: shift ? 'redo' : 'undo' });
          ui.tell(done ? (shift ? 'Land stroke redone' : 'Land stroke undone') : shift ? 'No land stroke to redo' : 'No land stroke to undo');
        },
      },
      Comma: { brushes: true, run: size(-1) },
      Period: { brushes: true, run: size(1) },
      // The developer's: the picture's size and smoothing, the levels' colours, still water or hours, and the hour's pace
      KeyU: { dev: true, act: 'toggleUpscale', run: () => ui.tell((upscale = scene.toggleUpscale()) === 1 ? 'Full size' : `Drawn ${Math.round(100 / upscale)}%`) },
      KeyV: { dev: true, act: 'toggleSmooth', run: () => ui.tell(scene.toggleSmooth() ? 'TAA on' : 'TAA off') },
      KeyL: { dev: true, act: 'toggleLevels', run: () => void scene.toggleLevels() },
      KeyN: { dev: true, act: 'freezeWater', run: () => ui.tell(scene.freezeWater() ? 'Water still' : 'Water runs') },
      KeyJ: { dev: true, act: 'freezeHour', run: () => ui.tell(scene.freezeHour() ? 'Hour still' : 'Hour runs') },
      BracketLeft: { dev: true, run: hasten(0.5) },
      BracketRight: { dev: true, run: hasten(2) },
    };
    /** Does what a key does as it goes down, from the keyboard or a thumb, where its binding lets it act. */
    const press = (code: string, shift = false) => {
      const key = keys[code];
      if (!key || !(key.idle || live()) || (key.dev && !dev()) || (key.brushes && !brushes.on)) return;
      if (key.act) {
        recorder?.act(key.act);
        gpu.did(key.act);
      }
      if (key.run?.(shift) !== false && key.verb) used(key.verb);
    };

    canvas.addEventListener(
      'mousedown',
      (event) => {
        if (touching) return;
        if (!locked()) {
          resume();
          return;
        }
        if (event.button === 1) {
          event.preventDefault();
          pickAimed();
          return;
        }
        if (event.button === 0 || event.button === 2) {
          const inverse = event.button === 2;
          if (use(inverse)) heldBlock = { inverse, next: performance.now() + 260 };
        }
      },
      listen,
    );
    document.addEventListener('mouseup', lift, listen);
    canvas.addEventListener('contextmenu', (event) => event.preventDefault(), listen);
    /** Turns the view by a mouse's movement or a drag, as fast as the settings say, upside down if inverted. */
    const look = (dx: number, dy: number) => player.turn(dx * settings.look, dy * settings.look * (settings.invert ? -1 : 1));
    document.addEventListener('mousemove', (event) => locked() && look(event.movementX, event.movementY), listen);
    /** A wheel event's mouse notches, as `wheelOf.notchesOf` reads them, told in the readout under `?wheel`. */
    const notchesOfEvent = (event: WheelEvent) => {
      // wheelDeltaY is not in the standard, but Chrome, Safari and Firefox give it
      const { wheelDeltaY, wheelDeltaX } = event as WheelEvent & { wheelDeltaY?: number; wheelDeltaX?: number };
      const sideways = event.deltaY === 0;
      const notches = wheelOf.notchesOf(sideways ? event.deltaX : event.deltaY, sideways ? wheelDeltaX : wheelDeltaY, event.deltaMode);
      if (address.wheel) wheeled = `wheel: ${notches ? 'mouse' : 'trackpad'}, deltaY ${event.deltaY}, deltaX ${event.deltaX}, wheelDeltaY ${wheelDeltaY}, wheelDeltaX ${wheelDeltaX}, mode ${event.deltaMode} · `;
      return notches;
    };
    canvas.addEventListener(
      'wheel',
      (event) => {
        event.preventDefault();
        if (brushes.on) {
          // Shift turns the wheel sideways on some systems; up grows a brush, down shrinks it
          const step = (event.shiftKey ? strengths : sizings).scroll(event.deltaY || event.deltaX, notchesOfEvent(event), event.timeStamp);
          if (step) {
            brushes.turn(-step, event.shiftKey ? 'strength' : 'radius');
            held();
          }
          return;
        }
        // Down picks the next block in the active hotbar palette, up the one before, as the number keys do
        const step = live() ? turns.scroll(event.deltaY, notchesOfEvent(event)) : 0;
        const kinds = activeKinds();
        if (step) choose(wheelOf.along(kinds, scene.selected as PaletteKind, step));
      },
      { ...listen, passive: false },
    );
    /** When the pointer last left play, whose Esc may still arrive as a key after the book opened for it. */
    let unlocked = -Infinity;
    document.addEventListener(
      'keydown',
      (event) => {
        // The book owns the keys while it is open: none reaches the world
        if (ui.reading) {
          if (!(event.code === 'Escape' && performance.now() - unlocked < 300)) ui.key(event);
          return;
        }
        const { code } = event;
        if (live() && (code === 'Tab' || MOVES.includes(code))) event.preventDefault();
        if (live() && MOVES.includes(code)) {
          player.keys.add(code);
          if (player.flying && code.startsWith('Alt')) used('speed');
        }
        if (event.repeat) return;
        press(code, event.shiftKey);
        if (!live()) return;
        // The number keys pick a brush while brushes are on, else a block
        const digit = Number(event.key);
        const kinds = activeKinds();
        if (brushes.on && digit >= 1 && digit <= BRUSH_NAMES.length) pick(BRUSH_NAMES[digit - 1]!);
        else if (!brushes.on && digit >= 1 && digit <= kinds.length) choose(kinds[digit - 1]!);
      },
      listen,
    );
    document.addEventListener(
      'keyup',
      (event) => {
        player.keys.delete(event.code);
        if (event.code === 'KeyG') releaseThrow();
      },
      listen,
    );
    /** Ends a stroke and lets go of the keys, the stick and every thumb held. */
    const letGo = () => {
      throwHeldAt = 0;
      lift();
      player.keys.clear();
      player.stick.fill(0);
      thumbs?.cancel();
    };
    window.addEventListener('blur', letGo, listen);
    document.addEventListener('visibilitychange', () => !document.hidden && scene.resetTiming(), listen);
    const release = () => {
      letGo();
      if (locked()) document.exitPointerLock?.();
    };
    /** Asks for the pointer on `target`, guarding browsers that return undefined or refuse lock. */
    const requestLock = (target: HTMLCanvasElement) => {
      if (typeof target.requestPointerLock !== 'function') {
        ui.tell('Pointer lock unavailable: click again, or open the page directly');
        return;
      }
      try {
        void Promise.resolve(target.requestPointerLock() as Promise<void> | undefined).catch(() => {
          ui.tell('Pointer lock unavailable: click again, or open the page directly');
        });
      } catch {
        ui.tell('Pointer lock unavailable: click again, or open the page directly');
      }
    };
    document.addEventListener(
      'pointerlockchange',
      () => {
        letGo();
        // Leaving play at a desk, as Esc does, opens the settings, unless the book opened first and
        // let go of the pointer, whose page it keeps; going back in closes the book
        if (playing && !locked() && !ui.reading) {
          unlocked = performance.now();
          ui.book(true, 'graphics');
        }
        if (locked()) ui.book(false);
        playing = locked();
        if (playing) hints.begin();
        ui.playing(playing);
      },
      listen,
    );
    document.addEventListener(
      'pointerlockerror',
      () => {
        if (!touching) ui.tell('Pointer lock unavailable: click again, or open the page directly');
      },
      listen,
    );
    // Turning the phone lets go of every thumb and stroke; the block, the tool and the hand stay
    portrait.addEventListener('change', () => touching && letGo(), listen);

    /** Asks for the pointer from the gesture that called, which a browser may refuse. */
    const resume = () => {
      if (!touching) requestLock(canvas);
    };
    /** Starts play by touch. */
    const play = () => {
      playing = true;
      hints.begin();
      ui.playing(true);
    };
    // Thumbs: on a phone or a tablet from the start, or anywhere from the first touch
    const layer = document.querySelector<HTMLElement>('#touch')!;
    const thumbsOn = () => {
      if (thumbs) return;
      touching = true;
      ui.touched();
      layer.hidden = false;
      thumbs = touchOf.create(
        layer,
        {
          move(right, forward) {
            player.stick.splice(0, 2, right, forward);
            if (right || forward) used('walk');
          },
          turn: look,
          hold: (code, down) => (down ? player.keys.add(code) : player.keys.delete(code)),
          use,
          lift,
          run: press,
        },
        [document.querySelector<HTMLElement>('#corner')!],
      );
      thumbs.setBare(ui.bared);
      layer.addEventListener('pointerdown', () => !playing && play(), { ...listen, capture: true });
      // A phone plays best filling the screen, which only a touch may ask for, as it ends, and a page
      // put on the home screen already does; either may be refused
      if (!installed) addEventListener('pointerup', () => void document.documentElement.requestFullscreen?.().catch(() => {}), { ...listen, capture: true, once: true });
      fit();
    };
    if (touching || matchMedia('(pointer: coarse)').matches) thumbsOn();
    canvas.addEventListener('pointerdown', (event) => event.pointerType === 'touch' && thumbsOn(), listen);

    // A world built again takes the last one's place, moves, hour and tool; a new visit arrives in the afternoon
    if (!kept) scene.day.hour = ARRIVAL;
    else {
      const { flying, pace: flown, hour, hastened, kind, brush, caught, edits } = kept;
      scene.blocks.restore(edits);
      // The wisps caught stay caught
      scene.wisps.recall(caught);
      if (player.flying !== flying) player.toggleFlying();
      player.setPace(flown);
      scene.day.hour = hour;
      scene.pace = hastened;
      choose(kind);
      if (brush.on) {
        brushes.toggle();
        brushes.choose(brush.name);
        brushes.setRadius(brush.radius);
        // The strength steps down from the brush's first to the kept one, one of the wheel's values
        for (let was = Number.NaN; brushes.strength > brush.strength && brushes.strength !== was; ) {
          was = brushes.strength;
          brushes.turn(-1, 'strength');
        }
      }
      held();
    }
    // The cover sweeps off once the session says the world is playable; going in on its own, a desk waits for its first click to take the pointer
    void generation.playable.then(() => {
      loading.ready(() => {
        if (touching) play();
        else if (navigator.userActivation?.isActive) requestLock(canvas);
      });
      if (profiling) loading.skip();
    });

    const tickHeld = () => {
      if (!heldBlock || !live() || brushes.on) return;
      const now = performance.now();
      if (now < heldBlock.next) return;
      heldBlock.next = now + 150;
      use(heldBlock.inverse);
    };
    attached = { scene, recorder, choose, palette: setPalette, stain: setStain, metal: setMetal, pick, pace, resume, release, held, tickHeld };
    return {
      destroy() {
        // What is held lets go first, a stroke and a thumb's repeat, while its listeners still hear
        letGo();
        kept = {
          place: { position: [...player.position] as [number, number, number], yaw: player.yaw, pitch: player.pitch },
          flying: player.flying,
          pace: player.pace,
          hour: scene.day.hour,
          hastened: scene.pace,
          kind: scene.selected,
          brush: { on: brushes.on, name: brushes.brush, radius: brushes.radius, strength: brushes.strength },
          caught: [...scene.wisps.caught],
          edits: scene.blocks.bricks.snapshot(),
        };
        abort.abort();
        thumbs?.destroy();
        thumbs = undefined;
        attached = undefined;
        if (locked()) document.exitPointerLock?.();
        playing = false;
        ui.playing(false);
      },
    };
  }

  /** Each frame's page work: the HUD and the hints, the brushes' ticks, the record and the readout. */
  function everyFrame(scene: Scene, frame: Frame) {
    lately.push(Math.round(frame.dt * 1000));
    if (lately.length > 12) lately.shift();
    turns.tick();
    ui.pace(scene.player.flying ? scene.player.pace : undefined);
    // The rate the settings show, over half a second while they are open
    timed = ui.reading ? { frames: timed.frames + 1, seconds: timed.seconds + frame.dt } : { frames: 0, seconds: 0 };
    if (timed.seconds >= 0.5) {
      options.rate(timed.frames / timed.seconds);
      timed = { frames: 0, seconds: 0 };
    }
    // A day begins at dawn
    const { hour } = scene.day;
    if (hour >= DAWN && dawned < DAWN) ui.tell(`Day ${++days}`);
    dawned = hour;

    // What the body does now, for the hints: wings and flight counted as the body tells they start, a dive once a glide
    const body = scene.player;
    for (const event of body.events) {
      if (event.told === 'wingsOpened') used('wings');
      if (event.told === 'flightOn') used('fly');
    }
    const diving = body.gliding && (dived || body.tuck > 0.5);
    if (diving && !dived) used('dive');
    dived = diving;
    const falling = body.can.wings;
    const { brushes } = scene;
    // Nothing is taught, and no teaching time passes, while the book or the prompt to turn the phone covers the cue
    const { prompt, step } = hints.update(frame.dt, {
      playing: playing && settings.hints && !ui.reading && !upright(),
      aiming: body.aim.found,
      editing: brushes.on,
      falling,
      gliding: body.gliding,
      flying: body.flying,
      dusk: hour >= DUSK[0] && hour < DUSK[1],
    });
    if (frame.index % 3 === 0) {
      // Hints off, nothing is marked untried either
      const untried = settings.hints ? hints.untried() : [];
      ui.hint(prompt, step, untried, hints.finished);
      ui.hour(hour, days);
      const { towards } = scene.day;
      ui.light([towards.x, towards.y, towards.z], body.yaw, scene.day.night);
      thumbs?.update(
        body.flying ? 'flight' : body.gliding ? 'wings' : falling ? 'fall' : body.can.lift ? 'swim' : 'foot',
        { brush: brushes.on ? brushes.brush : undefined, undo: brushes.undoable, redo: brushes.redoable, radius: brushes.radius, strength: brushes.strength, widest: brushes.sizes.at(-1), first: brushes.on ? firstOf(brushes) : undefined },
        untried,
      );
      attached?.held();
    }

    const recorder = attached?.recorder;
    if (brushes.on) {
      // A spring or a drain stands one at a time, so the brushes lay stone for them
      for (const tick of brushes.ticks(frame.dt, laidOf(scene.selected))) {
        if (brushes.apply(tick)) recorder?.command({ command: 'tick', tick });
      }
    } else {
      attached?.tickHeld();
    }
    if (recorder?.on) {
      const stopped = recorder.frame(frame);
      if (stopped) said = { words: stopped, until: performance.now() + 8000 };
    } else if (recorder) recorder.now = frame.time;
    if (frame.index % 15 === 0) readOut(scene, frame, recorder);
  }

  /** Writes the readout: a recording, the note it left, flight's speed and the developer's states, and under `?stats` the world's numbers. */
  function readOut(scene: Scene, frame: Frame, recorder: sessionOf.Recorder | undefined) {
    const { player, brushes, frozen } = scene;
    const flight = stats && player.flying ? `${Math.round(player.speed)} cells/s · ` : '';
    const recording = recorder?.on ? `● REC ${clockOf(recorder.seconds / 60)} · ` : '';
    const note = performance.now() < said.until ? `${said.words} · ` : '';
    // The tool and what it does stand over the bar; the readout gives the brush's numbers for diagnostics only
    const editing = `${wheeled}${stats && brushes.on ? `${brushes.describe()} · ` : ''}${frozen.water ? '❄ water · ' : ''}${frozen.hour ? '❄ hour · ' : ''}`;
    // Written only on a change, so a steady frame touches no DOM
    const hidden = !stats && !recording && !note && !editing && !flight;
    if (readout.hidden !== hidden) readout.hidden = hidden;
    if (!load) {
      const words = `${recording}${note}${flight}${editing}`.slice(0, -3);
      if (readout.textContent !== words) readout.textContent = words;
      return;
    }

    const { compiled, cpu, faces, lost, cache, budgeted, falls } = scene.stats();
    const [x, y, z] = player.position.map((along) => along.toFixed(0));
    const total = faces.reduce((sum, count) => sum + count, 0);
    const dropped = lost.reduce((sum, count) => sum + count, 0);
    const loaded =
      frame.time < 12 && load.world > 0 && load.mirror > 0
        ? ` · loaded in ${load.world.toFixed(0)} ms: script ${load.script.toFixed(0)}, ` +
          `pipelines ${compiled.toFixed(0)}, world ${(load.world - load.scene).toFixed(0)}, ` +
          `mirror ${(load.mirror - load.scene).toFixed(0)}`
        : '';
    readout.textContent =
      `${recording}${note}${flight}${editing}${x}, ${y}, ${z} · U ${upscale === 1 ? 'full size' : `drawn ${Math.round(100 / upscale)}%`}${budgeted === undefined ? '' : `, ${Math.round(budgeted * 100)}% for the budget`} · ${clockOf(scene.day.hour)} · ${total.toLocaleString('en')} faces` +
      `${dropped > 0 ? `, ${dropped.toLocaleString('en')} lost` : ''}` +
      `${cache?.refused ? ` · ${cache.refused.toLocaleString('en')} far columns kept their last shape, the run store full` : ''} · ` +
      `${falls.listed.toLocaleString('en')} falls${falls.lost > 0 ? `, ${falls.lost.toLocaleString('en')} left out` : ''}, ${falls.awake} water tiles awake · ` +
      `${cpu.toFixed(2)} ms CPU · kit ${import.meta.env.KIT_VERSION}${loaded}`;
  }

  prepared.resolve();
}
