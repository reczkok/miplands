import { NAME } from './name.ts';
import { brackenPictures } from './bracken.ts';
import * as web from '@typegpu/kit/web';
import type { TgpuRoot } from 'typegpu';
import { Kind, laidOf } from './cells.ts';
import * as hintsOf from './hints.ts';
import * as gpu from './gpu.ts';
import * as optionsOf from './options.ts';
import { VIEW, VIEWS, WATER, WATER_STEPS } from './reach.ts';
import * as rowsOf from './rows.ts';
import { KINDS, patterns } from './cubes.ts';
import { loading, negotiated } from './loading.ts';
import { paced } from './pace.ts';
import { createScene, type Loam, QUALITY, type Verb } from './scene.ts';
import { dev, flag, flagged, remember } from './dev.ts';
import * as sessionOf from './session.ts';
import { BRUSH_NAMES, inverseOf, toolOf } from './tools.ts';
import * as touchOf from './touch.ts';
import * as wheelOf from './wheel.ts';
import * as uiOf from './ui.ts';

const MOVES = ['KeyW', 'KeyA', 'KeyS', 'KeyD', 'Space', 'ShiftLeft', 'ShiftRight', 'AltLeft', 'AltRight'];

const canvas = document.querySelector('canvas')!;
canvas.ariaLabel = `${NAME}, a world of blocks`;
const readout = document.querySelector<HTMLElement>('#readout')!;
// The loading cover lands a block for each compile
gpu.observeCompiles({ ask: (entry) => loading.ask(entry), start: (entry) => loading.start(entry), settle: (entry) => loading.settle(entry) });
/** Resolves once the page's side below is made, which each generation's world is built after. */
let made!: () => void;
const prepared = new Promise<void>((resolve) => (made = resolve));
// The first device is asked for while the patterns load; a lost one builds the world again under a new cover, and a stop takes the cover away
gpu.begin(
  negotiated(),
  ['indirect-first-instance', 'timestamp-query'],
  async (root, generation) => {
    await prepared;
    return host(root, generation);
  },
  { recovering: () => loading.show('The graphics stopped. Building the world again…'), stalled: () => loading.stalled(), stopped: () => loading.stop() },
);
/** Whether the page runs from the home screen, which fills the screen without asking. */
const installed = matchMedia('(display-mode: fullscreen), (display-mode: standalone)').matches || (navigator as { standalone?: boolean }).standalone === true;
/**
 * With `?profile`: the GPU debug panel, a 2560 by 1440 picture, or as `?profile=3456x2234` gives,
 * the stage on `window.loam`, and `window.loamTime()`, which times the frame and the main pass's
 * parts in the views `measure.ts` names and resolves with the lines it measured.
 */
const profiling = flagged('profile');
/** With `?quality=low`, `medium`, `high` or `max`: that graphics preset, drawn at its own size while profiling too. */
const named = flag('quality');
const preset = named !== null && Object.hasOwn(QUALITY, named) ? (named as keyof typeof QUALITY) : undefined;
const [profiledWidth = 2560, profiledHeight = 1440] = (flag('profile') || '2560x1440').split('x').map(Number);
const stats = profiling || flagged('stats');
/** `?wheel` shows the last wheel event in the readout: whether it read as a mouse or a trackpad, and its deltas. */
const wheelShown = flagged('wheel');
/** With `?resolve=85`, a world drawn smaller resolves to 85% of the screen per side, which the finish scales up. */
const resolvedPercent = Number(flag('resolve'));
const resolved = resolvedPercent > 0 && resolvedPercent <= 100 ? resolvedPercent / 100 : undefined;
/** With `?world=90`, the world is drawn at 90% of the preset's size per side. */
const worldPercent = Number(flag('world'));
/** With `?budget=6`, the world is drawn smaller, down to half per side, while the picture's GPU time runs over 6 ms. */
const budgetMs = Number(flag('budget'));
/** The frames a second the loop may run, `?fps=30|60|max`. */
const fpsAsked = flag('fps');
/**
 * The settings the address fixes for the visit: its flags, `?puffs=flat` among them, and while
 * profiling every graphics setting, at full size and every refresh unless asked, so timings hold.
 */
const fixed: Partial<Record<optionsOf.Name, unknown>> = {
  quality: preset ?? (profiling ? 'max' : undefined),
  view: VIEWS.find((view) => view === Number(flag('view'))) ?? (profiling ? 1 : undefined),
  water: WATER_STEPS.find((water) => water === Number(flag('water'))) ?? (profiling ? 1 : undefined),
  fps: fpsAsked === 'max' ? 0 : Number(fpsAsked) > 0 ? Number(fpsAsked) : profiling ? 0 : undefined,
  world: worldPercent > 0 && worldPercent <= 100 ? worldPercent / 100 : profiling ? 1 : undefined,
  budget: budgetMs > 0 ? budgetMs : profiling ? 0 : undefined,
  puffs: flag('puffs') === 'flat' ? 'flat' : profiling ? 'full' : undefined,
};
/** The player's settings, the View distance and Water step as chosen: the page loads with them as far as the adapter's limits hold, `VIEW` and `WATER`. */
const settings = optionsOf.load(fixed);
remember();
document.querySelector<HTMLElement>('#dev')!.hidden = !dev();
let fps = settings.fps;
/** How many times smaller per side the world is drawn than shown. */
const smallerOf = (preset: (typeof QUALITY)[keyof typeof QUALITY]) => preset.upscale / ('share' in preset ? preset.share : 1);
let upscale = smallerOf(QUALITY[settings.quality]);
readout.hidden = !stats;
/** When each part of the load ended, in milliseconds since the navigation. */
const load = stats ? { script: performance.now(), scene: 0, world: 0, mirror: 0 } : undefined;

const debug = profiling ? (await import('@typegpu/kit/debug')).gpuDebug : undefined;
const watching = debug?.install();
watching?.start();
if (debug) Object.assign(window, { loamDebug: watching, measureText: debug.measureText });
const timing = profiling ? await import('./measure.ts') : undefined;

const clockOf = (hour: number) =>
  `${String(Math.floor(hour)).padStart(2, '0')}:${String(Math.floor((hour % 1) * 60)).padStart(2, '0')}`;

const patterned = await patterns();
const blocks = brackenPictures(patterned);

/** What the hints taught so far, kept between visits. */
const SAVED = 'loam.hints';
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
/** The first button's word where the brush's state changes it: Level's once sampled, Grade's as its ends are set. */
const firstOf = ({ brush, pad, grade }: Loam['brushes']) => {
  if (brush === 'level') return pad.level !== undefined ? { word: 'Level', icon: 'heap' } : undefined;
  if (brush !== 'grade') return undefined;
  return grade.end ? { word: 'Grade', icon: 'heap' } : grade.start ? { word: 'End', icon: 'heap' } : undefined;
};
/** The acts only the developer switch's keys do. */
const DEV_ACTS = new Set<sessionOf.Act>(['toggleUpscale', 'toggleSmooth', 'toggleLevels', 'freezeWater', 'freezeHour']);
/** The keys that do a verb the hints teach. */
const VERBS: Record<string, hintsOf.Verb> = { KeyG: 'charge', KeyB: 'set', KeyM: 'big', KeyR: 'water', KeyT: 'hour', Tab: 'brushes', KeyW: 'walk', KeyA: 'walk', KeyS: 'walk', KeyD: 'walk' };
/** Choosing a block, which a tapped cube does as keys 1 to 9 do; the scene sets it once attached. */
let choose = (_kind: number) => {};
/** Goes back into play at a desk, as a click beside the book does. */
let resume = () => {};
/** Lets go of everything held, a stroke, keys, the stick and the pointer, as the book opens. */
let release = () => {};
/** Names the tool in hand over the bar, once attached. */
let held = () => {};
/** Takes a brush, by its key or its tile, once attached. */
let pick = (_brush: string) => {};
/** Whether the phone stands upright, which the prompt to turn it covers, once attached. */
let upright = () => false;
/** Sets flight's pace, which a thumb slides; the scene sets it once attached. */
let pace = (_pace: number) => {};
/** The last wheel event, as `?wheel` tells it in the readout. */
let wheeled = '';
/** Writes the frames a second the game draws on the settings' pages, once they are made. */
let rate = (_fps: number) => {};
/** The frame times since the rate was last written. */
let timed = { frames: 0, seconds: 0 };
/** The last frames' times in milliseconds, for a record of a lost device. */
const lately: number[] = [];
const ui = uiOf.create(patterned, {
  choose: (kind) => choose(kind),
  pick: (brush) => pick(brush),
  pace: (to) => pace(to),
  opened: () => release(),
  // A click, a tap or H that closes the book is a gesture that may take the pointer back; Esc is not one
  closed: (gesture) => gesture && resume(),
});
ui.select(Kind.soil);
// ?photo starts the visit with the HUD hidden, for a recording, and needs no developer switch, whose chip would show
if (new URLSearchParams(location.search).has('photo')) ui.bare();
/** The hours of the evening, when skipping to the morning is offered. */
const DUSK = [18, 20.5] as const;
/** Goes into the world from the loading screen, once attached. */
let enter: (() => void) | undefined;
/** Whether play is by touch, the thumbs' controls then, and whether the view is in play. */
let touching = false;
let thumbs: ReturnType<typeof touchOf.create> | undefined;
let playing = false;
/** Whether the glide has dived since the wings opened, for the hints. */
let dived = false;
/** The hour a day begins, the days begun and the hour last frame. */
const DAWN = 6;
/** The hour a visit starts at: the afternoon, with golden hour some seven minutes in. */
const ARRIVAL = 14;
let days = 1;
let dawned = Number.NaN;
/** The session's record, kept from the load under the developer switch, which `O` starts and stops, and what the readout says of it until when. */
let session: ReturnType<typeof sessionOf.create> | undefined;
let said = { words: '', until: 0 };
/** The wheel's turns, which pick the hotbar's blocks, or size a brush, or with Shift set its strength. */
const turns = wheelOf.create();
const sizings = wheelOf.sizing();
const strengths = wheelOf.sizing();
/** The world in play, while one is attached, which the settings change. */
let world: Loam | undefined;
/**
 * What a world built again after a lost device keeps of the last: where the player stood and
 * faced, how they moved, the hour and its pace, the block and the brush in hand, and the wisps
 * caught. The water starts fresh. Block edits come back once dive ②'s edit journal lands: its replay into the new world
 * belongs beside where this is restored, in `attach`.
 */
let kept:
  | {
      readonly place: { readonly position: readonly [number, number, number]; readonly yaw: number; readonly pitch: number };
      readonly flying: boolean;
      readonly pace: number;
      readonly hour: number;
      readonly hastened: number;
      readonly kind: number;
      readonly brush: { readonly on: boolean; readonly name: string; readonly radius: number; readonly strength: number };
      readonly caught: readonly string[];
    }
  | undefined;

/** Sizes the thumbs' buttons and puts the stick on its side, as the settings say. */
const fit = () => {
  document.body.style.setProperty('--s', String(settings.buttons));
  thumbs?.setStickSide(settings.stick);
  ui.hand(settings.stick);
};
({ rate } = optionsOf.create(
  ui.settings,
  patterned,
  settings,
  new Set((Object.keys(fixed) as optionsOf.Name[]).filter((name) => fixed[name] !== undefined)),
  { world: `${Math.round(settings.world * 100)}%`, budget: settings.budget ? `${settings.budget} ms` : 'Off', fps: settings.fps ? String(settings.fps) : 'Max' },
  { view: VIEW, water: WATER },
  (name) => {
    // Without a world, as one is built again, the next takes the settings as they are
    if (name === 'quality') {
      upscale = smallerOf(QUALITY[settings.quality]);
      return world?.setQuality(QUALITY[settings.quality]);
    }
    if (name === 'water' && world) world.fluid.steps = settings.water;
    if (name === 'fps') fps = settings.fps;
    if (name === 'world') world?.setWorld(settings.world);
    if (name === 'budget') world?.setBudget(settings.budget || undefined);
    if (name === 'puffs') return world?.setFlatPuffs(settings.puffs === 'flat');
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
));

/** Hosts generation `generation`'s world on `root`, in the place and with the tool the last one kept. */
function host(root: TgpuRoot, generation: gpu.Generation) {
  gpu.tell({ quality: settings.quality, view: VIEW, water: WATER, budget: settings.budget, world: settings.world });
  /** Whether the world has told the session it is ready. */
  let readied = false;
  return web.host(
    createScene,
    { ...QUALITY[settings.quality], blocks, stats, resolved, world: settings.world, budget: settings.budget || undefined, flatPuffs: settings.puffs === 'flat', bob: settings.bob, after: generation.playable, ...(kept && { place: kept.place }), asked: () => loading.asked(), compiled: () => loading.compiled(), tell: (words: string) => ui.tell(words) },
    {
      canvas,
      schedule: paced(() => fps),
      root,
      size: profiling ? { width: profiledWidth, height: profiledHeight } : undefined,

      attach(stage) {
        const { scene } = stage;
        world = scene;
        scene.preview = !ui.bared;
        if (load) load.scene = performance.now();
        const recorder = dev() ? sessionOf.create(scene, { width: () => canvas.clientWidth, height: () => canvas.clientHeight, upscale: () => upscale }) : undefined;
        session = recorder;
        if (dev()) Object.assign(window, { loam: stage });
        if (profiling && watching && timing) {
          Object.assign(window, { loam: stage, loamLoad: load, loamTime: (options?: Parameters<typeof timing.timeViews>[2]) => timing.timeViews(scene, watching, options) });
        }
        const abort = new AbortController();
        const listen = { signal: abort.signal };
        const locked = () => document.pointerLockElement === canvas;
        /** Whether the keys act: the pointer locked at a desk, or always once touched. */
        const live = () => locked() || touching;

        const { brushes, player } = scene;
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
        const lift = () => {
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
        // ?speed=N runs the hour N times faster from the start; [ and ] halve and double it
        scene.pace = Number(flag('speed') ?? 1) || 1;
        /** A brush's name as the HUD says it. */
        const named = (brush: string) => `${toolOf(brush).name} brush`;
        /** Names the tool in hand over the bar. */
        held = () => ui.tool(brushes.on ? brushes.brush : undefined, brushes.on ? resultOf() : '');
        pick = (brush) => {
          if (!brushes.on || brushes.brush === brush) return;
          lift();
          ui.tell(named(brushes.choose(brush)));
          held();
        };
        /** What the fill would do where the eye lands, in words; for the other brushes their size, and the strength of those it changes. */
        const resultOf = () => {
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
        };
        const actions: Record<string, [sessionOf.Act, () => void] | undefined> = {
          KeyF: ['toggleFlying', () => player.toggleFlying()],
          KeyT: ['skip', () => ui.tell(scene.day.skip())],
          // The developer's: the picture's size and smoothing, the levels' colours, and still water or hours
          KeyU: ['toggleUpscale', () => ui.tell((upscale = scene.toggleUpscale()) === 1 ? 'Full size' : `Drawn ${Math.round(100 / upscale)}%`)],
          KeyV: ['toggleSmooth', () => ui.tell(scene.toggleSmooth() ? 'TAA on' : 'TAA off')],
          KeyL: ['toggleLevels', () => scene.toggleLevels()],
          KeyN: ['freezeWater', () => ui.tell(scene.freezeWater() ? 'Water still' : 'Water runs')],
          KeyJ: ['freezeHour', () => ui.tell(scene.freezeHour() ? 'Hour still' : 'Hour runs')],
          Tab: ['toggleBrushes', () => {
            lift();
            ui.tell(brushes.toggle() ? named(brushes.brush) : 'Blocks');
            held();
          }],
        };
        /** The keys that give a command on the world, by the verb each gives. */
        const commands: Record<string, Verb | undefined> = { KeyG: 'throw', KeyB: 'set', KeyM: 'big' };
        /** Does a verb where the player aims and records it, and says whether the world accepted it. */
        const give = (verb: Verb) => {
          gpu.did(verb);
          const done = scene.use(verb);
          if (done) recorder?.command(done);
          return !!done;
        };
        pace = (to) => {
          player.setPace(to);
          used('speed');
        };
        choose = (kind) => {
          recorder?.act('select', kind);
          scene.select(kind);
          ui.select(kind);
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
        /** What a key does as it goes down, from the keyboard or a thumb. */
        const press = (code: string, shift = false) => {
          // - and = slow and speed flight
          if ((code === 'Minus' || code === 'Equal') && player.flying) pace(player.pace + (code === 'Equal' ? 1 : -1));
          if (dev() && (code === 'BracketLeft' || code === 'BracketRight')) {
            scene.pace = Math.min(64, scene.pace * (code === 'BracketRight' ? 2 : 0.5));
            return ui.tell(scene.pace === 1 ? 'Time at its own pace' : `Time ×${scene.pace}`);
          }
          const command = actions[code];
          if (command && (dev() || !DEV_ACTS.has(command[0]))) {
            const [act, run] = command;
            recorder?.act(act);
            gpu.did(act);
            run();
          }
          const given = commands[code];
          const accepted = given !== undefined && give(given);
          const verb = VERBS[code];
          if (verb && (verb !== 'brushes' || brushes.on) && (given === undefined || accepted)) used(verb);
          // R takes the water brush, and from it the fill
          if (code === 'KeyR') {
            lift();
            if (!brushes.on) {
              recorder?.act('toggleBrushes');
              brushes.toggle();
            }
            ui.tell(named(brushes.choose(brushes.brush === 'water' ? 'fill' : 'water')));
            held();
          }
          // Comma and Period size the brush; with Shift they set its strength, Comma going round from the weakest to full
          if (brushes.on && (code === 'Comma' || code === 'Period')) {
            brushes.turn(code === 'Period' ? 1 : -1, shift ? 'strength' : 'radius', shift && code === 'Comma');
            held();
          }
          if (brushes.on && code === 'KeyX') {
            lift();
            ui.tell(named(brushes.cycle()));
            held();
          }
          // Undo takes back land strokes only, and says so, never a pour
          if (brushes.on && code === 'KeyZ') {
            lift();
            const done = shift ? brushes.redo() : brushes.undo();
            if (done) recorder?.command({ command: shift ? 'redo' : 'undo' });
            ui.tell(done ? (shift ? 'Land stroke redone' : 'Land stroke undone') : shift ? 'No land stroke to redo' : 'No land stroke to undo');
          }
        };
        canvas.addEventListener(
          'mousedown',
          (event) => {
            if (touching) return;
            if (!locked()) resume();
            else if (event.button === 0 || event.button === 2) use(event.button === 2);
          },
          listen,
        );
        document.addEventListener('mouseup', lift, listen);
        canvas.addEventListener('contextmenu', (event) => event.preventDefault(), listen);
        /** Turns the view by a mouse's movement or a drag, as fast as the settings say, upside down if inverted. */
        const look = (dx: number, dy: number) => player.turn(dx * settings.look, dy * settings.look * (settings.invert ? -1 : 1));
        document.addEventListener(
          'mousemove',
          (event) => {
            if (locked()) look(event.movementX, event.movementY);
          },
          listen,
        );
        /** A wheel event's mouse notches, as `wheelOf.notchesOf` reads them, told in the readout under `?wheel`. */
        const notchesOfEvent = (event: WheelEvent) => {
          // wheelDeltaY is not in the standard, but Chrome, Safari and Firefox give it
          const { wheelDeltaY, wheelDeltaX } = event as WheelEvent & { wheelDeltaY?: number; wheelDeltaX?: number };
          const sideways = event.deltaY === 0;
          const notches = wheelOf.notchesOf(sideways ? event.deltaX : event.deltaY, sideways ? wheelDeltaX : wheelDeltaY, event.deltaMode);
          if (wheelShown) wheeled = `wheel: ${notches ? 'mouse' : 'trackpad'}, deltaY ${event.deltaY}, deltaX ${event.deltaX}, wheelDeltaY ${wheelDeltaY}, wheelDeltaX ${wheelDeltaX}, mode ${event.deltaMode} · `;
          return notches;
        };
        canvas.addEventListener(
          'wheel',
          (event) => {
            if (brushes.on) {
              event.preventDefault();
              // Shift turns the wheel sideways on some systems; up grows a brush, down shrinks it
              const step = (event.shiftKey ? strengths : sizings).scroll(event.deltaY || event.deltaX, notchesOfEvent(event), event.timeStamp);
              if (step) {
                brushes.turn(-step, event.shiftKey ? 'strength' : 'radius');
                held();
              }
              return;
            }
            // Down picks the next block in the hotbar, up the one before, as the number keys do
            event.preventDefault();
            const step = live() ? turns.scroll(event.deltaY, notchesOfEvent(event)) : 0;
            if (step) choose(wheelOf.along(KINDS, scene.selected as (typeof KINDS)[number], step));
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
            if (event.code === 'KeyH' && !event.repeat) return ui.book(true, 'ways');
            // Esc opens the settings, from the start screen too; in play the browser also lets go of the pointer
            if (event.code === 'Escape' && !event.repeat) return ui.book(true, 'graphics');
            if (event.code === 'KeyP' && !event.repeat) photo();
            if (recorder && event.code === 'KeyO' && !event.repeat) said = { words: recorder.toggle(), until: performance.now() + 4000 };
            if (!live()) return;
            if (event.code === 'Tab') event.preventDefault();
            if (MOVES.includes(event.code)) {
              event.preventDefault();
              player.keys.add(event.code);
              if (player.flying && event.code.startsWith('Alt')) used('speed');
            }
            if (event.repeat) return;
            press(event.code, event.shiftKey);
            // The number keys pick a brush while brushes are on, else a block
            const digit = Number(event.key);
            if (brushes.on && digit >= 1 && digit <= BRUSH_NAMES.length) pick(BRUSH_NAMES[digit - 1]!);
            else if (!brushes.on && digit >= 1 && digit <= KINDS.length) choose(KINDS[digit - 1]!);
          },
          listen,
        );
        document.addEventListener('keyup', (event) => player.keys.delete(event.code), listen);
        /** Ends a stroke and lets go of the keys, the stick and every thumb held. */
        const letGo = () => {
          lift();
          player.keys.clear();
          player.stick.fill(0);
          thumbs?.cancel();
        };
        window.addEventListener('blur', letGo, listen);
        release = () => {
          letGo();
          if (locked()) document.exitPointerLock();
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
        // Turning the phone lets go of every thumb and stroke; the block, the tool and the hand stay
        const portrait = matchMedia('(orientation: portrait)');
        portrait.addEventListener('change', () => touching && letGo(), listen);
        /** Whether the phone stands upright, which the prompt to turn it covers. */
        upright = () => touching && portrait.matches;

        // Thumbs: on a phone or a tablet from the start, or anywhere from the first touch
        const layer = document.querySelector<HTMLElement>('#touch')!;
        const thumbsOn = () => {
          if (thumbs) return;
          touching = true;
          ui.touched();
          layer.hidden = false;
          thumbs = touchOf.create(layer, {
            move(right, forward) {
              player.stick.splice(0, 2, right, forward);
              if (right || forward) used('walk');
            },
            turn: look,
            hold: (code, down) => (down ? player.keys.add(code) : player.keys.delete(code)),
            use,
            lift,
            run: (code, shift) => (code === 'KeyP' ? photo() : press(code, shift)),
          }, [document.querySelector<HTMLElement>('#corner')!]);
          thumbs.setBare(ui.bared);
          layer.addEventListener('pointerdown', () => !playing && play(), { ...listen, capture: true });
          // A phone plays best filling the screen, which only a touch may ask for, as it ends, and a page
          // put on the home screen already does; either may be refused
          if (!installed) addEventListener('pointerup', () => void document.documentElement.requestFullscreen?.().catch(() => {}), { ...listen, capture: true, once: true });
          fit();
        };
        /** Asks for the pointer from the gesture that called, which a browser may refuse. */
        resume = () => {
          if (!touching) Promise.resolve(canvas.requestPointerLock() as Promise<void> | undefined).catch(() => {});
        };
        /** Starts play by touch. */
        const play = () => {
          playing = true;
          hints.begin();
          ui.playing(true);
        };
        enter = () => {
          if (touching) play();
          // Going in on its own, a desk waits for its first click to take the pointer
          else if (navigator.userActivation?.isActive) void canvas.requestPointerLock().catch(() => {});
        };
        if (touching || matchMedia('(pointer: coarse)').matches) thumbsOn();
        canvas.addEventListener('pointerdown', (event) => event.pointerType === 'touch' && thumbsOn(), listen);

        // A world built again takes the last one's place, moves, hour and tool; a new visit arrives in the afternoon
        if (!kept) scene.day.hour = ARRIVAL;
        if (kept) {
          const { flying, pace: flown, hour, hastened, kind, brush, caught } = kept;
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
        // The cover sweeps off once the session says the world is playable
        void generation.playable.then(() => {
          loading.ready(enter!);
          if (profiling) loading.skip();
        });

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
            };
            abort.abort();
            thumbs?.destroy();
            thumbs = undefined;
            world = undefined;
            if (locked()) document.exitPointerLock();
            playing = false;
            ui.playing(false);
          },
        };
      },

      onFrame({ scene, root }, frame) {
        lately.push(Math.round(frame.dt * 1000));
        if (lately.length > 12) lately.shift();
        turns.tick();
        ui.pace(scene.player.flying ? scene.player.pace : undefined);
        // The rate the settings show, over half a second while they are open
        timed = ui.reading ? { frames: timed.frames + 1, seconds: timed.seconds + frame.dt } : { frames: 0, seconds: 0 };
        if (timed.seconds >= 0.5) {
          rate(timed.frames / timed.seconds);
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
        // Nothing is taught, and no teaching time passes, while the book or the prompt to turn the phone covers the cue
        const { prompt, step } = hints.update(frame.dt, {
          playing: playing && settings.hints && !ui.reading && !upright(),
          aiming: body.aim.found,
          editing: scene.brushes.on,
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
          const { brushes } = scene;
          thumbs?.update(body.flying ? 'flight' : body.gliding ? 'wings' : falling ? 'fall' : body.can.lift ? 'swim' : 'foot', { brush: brushes.on ? brushes.brush : undefined, undo: brushes.undoable, redo: brushes.redoable, radius: brushes.radius, strength: brushes.strength, widest: brushes.sizes.at(-1), first: brushes.on ? firstOf(brushes) : undefined }, untried);
          held();
        }

        if (!readied && scene.blocks.ready) {
          readied = true;
          generation.ready();
        }
        if (load) {
          if (load.world === 0) {
            load.world = -1;
            void root.device.queue.onSubmittedWorkDone().then(() => (load.world = performance.now()));
          }
          if (load.mirror === 0 && scene.blocks.ready) load.mirror = performance.now();
        }
        const { brushes } = scene;
        if (brushes.on) {
          // A spring or a drain stands one at a time, so the brushes lay stone for them
          for (const tick of brushes.ticks(frame.dt, laidOf(scene.selected))) {
            if (brushes.apply(tick)) session?.command({ command: 'tick', tick });
          }
        }
        if (session?.on) {
          const stopped = session.frame(frame);
          if (stopped) said = { words: stopped, until: performance.now() + 8000 };
        } else if (session) session.now = frame.time;
        if (frame.index % 15 !== 0) return;
        const { player } = scene;
        const flight = stats && player.flying ? `${Math.round(player.speed)} cells/s · ` : '';
        const recording = session?.on ? `● REC ${clockOf(session.seconds / 60)} · ` : '';
        const note = performance.now() < said.until ? `${said.words} · ` : '';
        const { frozen } = scene;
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
      },

      onError(error) {
        generation.fail(error);
        readout.hidden = false;
        readout.textContent = String(error);
      },
    },
  );
}
made();
