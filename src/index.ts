import * as web from '@typegpu/kit/web';
import { Kind } from './cells.ts';
import * as hintsOf from './hints.ts';
import { PATTERNS } from './faces.ts';
import { createScene, FEATURES, QUALITY, UPSCALE } from './scene.ts';
import * as sessionOf from './session.ts';
import * as touchOf from './touch.ts';
import * as uiOf from './ui.ts';

const MOVES = ['KeyW', 'KeyA', 'KeyS', 'KeyD', 'Space', 'ShiftLeft', 'ShiftRight', 'AltLeft', 'AltRight'];

const canvas = document.querySelector('canvas')!;
const readout = document.querySelector<HTMLElement>('#readout')!;
const query = new URLSearchParams(location.search);
/**
 * With `?profile`: the GPU debug panel, a 2560 by 1440 picture, or as `?profile=3456x2234` gives,
 * the stage on `window.loam`, and `window.loamTime()`, which times the frame and the main pass's
 * parts in the views `measure.ts` names and resolves with the lines it measured.
 */
const profiling = query.has('profile');
/** With `?quality=low`, `medium` or `max`: that graphics preset, drawn at its own size while profiling too. */
const named = query.get('quality');
const quality = named !== null && Object.hasOwn(QUALITY, named) ? QUALITY[named as keyof typeof QUALITY] : undefined;
/** How many times smaller per side the world is drawn than shown: full size while profiling without a preset, so timings hold. */
let upscale: number = quality?.upscale ?? (profiling ? 1 : UPSCALE);
const [profiledWidth = 2560, profiledHeight = 1440] = (query.get('profile') || '2560x1440').split('x').map(Number);
const stats = profiling || query.has('stats');
/** With `?resolve=85`, a world drawn smaller resolves to 85% of the screen per side, which the finish scales up. */
const resolvedPercent = Number(query.get('resolve'));
const resolved = resolvedPercent > 0 && resolvedPercent <= 100 ? resolvedPercent / 100 : undefined;
/** With `?world=90`, the world is drawn at 90% of the preset's size per side. */
const worldPercent = Number(query.get('world'));
const world = worldPercent > 0 && worldPercent <= 100 ? worldPercent / 100 : undefined;
/** With `?budget=6`, the world is drawn smaller, down to half per side, while the picture's GPU time runs over 6 ms. */
const budgetMs = Number(query.get('budget'));
const budget = budgetMs > 0 ? budgetMs : undefined;
/** With `?puffs=flat`, a big charge's plume lights each puff once rather than at every pixel. */
const flatPuffs = query.get('puffs') === 'flat';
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

/** The blocks' patterns: a strip of square layers, cut apart. */
const strip = await (await fetch(`${import.meta.env.BASE_URL}blocks.png`)).blob();
const side = (await createImageBitmap(strip)).width;
const blocks = await Promise.all(
  Array.from({ length: PATTERNS }, (_, layer) =>
    createImageBitmap(strip, 0, layer * side, side, side, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' }),
  ),
);

/** The verbs used so far, kept between visits. */
const SAVED = 'loam.hints';
const hints = hintsOf.create(
  (() => {
    try {
      return JSON.parse(localStorage.getItem(SAVED) ?? '') as hintsOf.Saved;
    } catch {
      return undefined;
    }
  })(),
);
const used = (verb: hintsOf.Verb) => {
  if (!hints.use(verb)) return;
  try {
    localStorage.setItem(SAVED, JSON.stringify(hints.saved));
  } catch {
    // Unsaved, the hints start over on the next visit
  }
};
/** The keys that do a verb the hints teach. */
const VERBS: Record<string, hintsOf.Verb> = { KeyG: 'charge', KeyB: 'set', KeyM: 'big', KeyQ: 'heap', KeyR: 'spring', KeyT: 'hour', Tab: 'brushes', KeyW: 'walk', KeyA: 'walk', KeyS: 'walk', KeyD: 'walk' };
/** Choosing a block, which a tapped cube does as keys 1 to 7 do; the scene sets it once attached. */
let choose = (_kind: number) => {};
const ui = await uiOf.create(blocks, (kind) => choose(kind));
ui.select(Kind.soil);
/** The hours of the evening, when skipping to the morning is offered. */
const DUSK = [18, 20.5] as const;
/** Whether play is by touch, the thumbs' controls then, and whether the view is in play. */
let touching = false;
let thumbs: ReturnType<typeof touchOf.create> | undefined;
let playing = false;
/** The body's height last frame and what it did, for the hints. */
let lastY = Number.NaN;
let was = { gliding: false, flying: false, dived: false };
/** The hour a day begins, the days begun, the hour last frame and the wisps told of. */
const DAWN = 6;
let days = 1;
let dawned = Number.NaN;
let wisps = 0;
/** The session's record, which `O` starts and stops, and what the readout says of it until when. */
let session: ReturnType<typeof sessionOf.create> | undefined;
let said = { words: '', until: 0 };
/** Flight's speed as last shown, which the readout shows for a while after it changes or flight begins. */
let flown = { speed: 0, until: 0 };

web.host(
  createScene,
  { ...quality, blocks, upscale, stats, resolved, world, budget, flatPuffs, treeBench: query.get('bench') === 'trees', tell: (words: string) => ui.tell(words) },
  {
    canvas,
    optionalFeatures: ['indirect-first-instance', 'timestamp-query', ...FEATURES],
    size: profiling ? { width: profiledWidth, height: profiledHeight } : undefined,

    attach(stage) {
      const { scene } = stage;
      if (load) load.scene = performance.now();
      const recorder = sessionOf.create(scene, { width: () => canvas.clientWidth, height: () => canvas.clientHeight, upscale: () => upscale });
      session = recorder;
      Object.assign(window, { loam: stage });
      if (profiling && watching && timing) {
        Object.assign(window, { loam: stage, loamLoad: load, loamTime: (options?: Parameters<typeof timing.timeViews>[2]) => timing.timeViews(scene, watching, options) });
      }
      const abort = new AbortController();
      const listen = { signal: abort.signal };
      const locked = () => document.pointerLockElement === canvas;
      /** Whether the keys act: the pointer locked at a desk, or always once touched. */
      const live = () => locked() || touching;

      const { brushes, player } = scene;
      const lift = () => {
        if (!brushes.stroking) return;
        recorder.act('lift');
        brushes.lift();
      };
      // ?speed=N runs the hour N times faster from the start; [ and ] halve and double it
      scene.pace = Number(query.get('speed') ?? 1) || 1;
      const actions: Record<string, [sessionOf.Act, () => void] | undefined> = {
        KeyF: ['toggleFlying', () => player.toggleFlying()],
        KeyT: ['skip', () => scene.day.skip()],
        KeyG: ['throwCharge', () => scene.throwCharge()],
        KeyB: ['setCharge', () => scene.setCharge()],
        KeyM: ['throwBig', () => scene.throwBig()],
        KeyQ: ['raise', () => scene.raise()],
        KeyR: ['spring', () => scene.spring()],
        KeyU: ['toggleUpscale', () => ui.tell((upscale = scene.toggleUpscale()) === 1 ? 'Full size' : `Drawn 1/${upscale}`)],
        KeyV: ['toggleSmooth', () => ui.tell(scene.toggleSmooth() ? 'TAA on' : 'TAA off')],
        KeyL: ['toggleLevels', () => scene.toggleLevels()],
        KeyN: ['freezeWater', () => ui.tell(scene.freezeWater() ? 'Water still' : 'Water runs')],
        KeyJ: ['freezeHour', () => ui.tell(scene.freezeHour() ? 'Hour still' : 'Hour runs')],
        Tab: ['toggleBrushes', () => {
          lift();
          ui.tell(brushes.toggle() ? 'Brushes' : 'Brushes off');
        }],
      };
      choose = (kind) => {
        recorder.act('select', kind);
        scene.select(kind);
        ui.select(kind);
      };
      /** Digs, or places with `inverse`, or starts a brush stroke; false for a stroke, which a held press does not repeat. */
      const use = (inverse: boolean) => {
        if (brushes.on) {
          brushes.press(inverse);
          return false;
        }
        recorder.act(inverse ? 'place' : 'dig');
        if (inverse) scene.place();
        else scene.dig();
        used(inverse ? 'place' : 'dig');
        return true;
      };
      /** What a key does as it goes down, from the keyboard or a thumb. */
      const press = (code: string, shift = false) => {
        if (code === 'BracketLeft' || code === 'BracketRight') {
          scene.pace = Math.min(64, scene.pace * (code === 'BracketRight' ? 2 : 0.5));
          return ui.tell(scene.pace === 1 ? 'Time at its own pace' : `Time ×${scene.pace}`);
        }
        const command = actions[code];
        if (command) {
          const [act, run] = command;
          recorder.act(act);
          run();
        }
        const verb = VERBS[code];
        if (verb && (verb !== 'brushes' || brushes.on)) used(verb);
        if (brushes.on && code === 'KeyX') {
          lift();
          ui.tell(brushes.cycle());
        }
        if (brushes.on && code === 'KeyZ') {
          lift();
          recorder.act(shift ? 'redo' : 'undo');
          if (!(shift ? brushes.redo() : brushes.undo())) ui.tell(shift ? 'Nothing to redo' : 'Nothing to undo');
        }
      };
      canvas.addEventListener(
        'mousedown',
        (event) => {
          if (touching) return;
          if (!locked()) void canvas.requestPointerLock();
          else if (event.button === 0 || event.button === 2) use(event.button === 2);
        },
        listen,
      );
      document.addEventListener('mouseup', lift, listen);
      canvas.addEventListener('contextmenu', (event) => event.preventDefault(), listen);
      document.addEventListener(
        'mousemove',
        (event) => {
          if (locked()) player.turn(event.movementX, event.movementY);
        },
        listen,
      );
      canvas.addEventListener(
        'wheel',
        (event) => {
          if (brushes.on) {
            event.preventDefault();
            // Shift turns the wheel sideways on some systems
            brushes.turn(event.deltaY || event.deltaX, event.shiftKey ? 'strength' : 'radius');
            return;
          }
          if (!player.flying) return;
          event.preventDefault();
          player.scroll(event.deltaY);
          used('speed');
        },
        { ...listen, passive: false },
      );
      document.addEventListener(
        'keydown',
        (event) => {
          if (event.code === 'KeyH' && !event.repeat) ui.keys();
          if (event.code === 'KeyP' && !event.repeat) ui.bare();
          if (event.code === 'KeyO' && !event.repeat) said = { words: recorder.toggle(), until: performance.now() + 4000 };
          if (!live()) return;
          if (event.code === 'Tab') event.preventDefault();
          if (MOVES.includes(event.code)) {
            event.preventDefault();
            player.keys.add(event.code);
            if (player.flying && event.code.startsWith('Alt')) used('speed');
          }
          if (event.repeat) return;
          press(event.code, event.shiftKey);
          const kind = Number(event.key);
          if (kind >= Kind.soil && kind <= Kind.leaf) choose(kind);
        },
        listen,
      );
      document.addEventListener('keyup', (event) => player.keys.delete(event.code), listen);
      window.addEventListener(
        'blur',
        () => {
          lift();
          player.keys.clear();
          player.stick.fill(0);
        },
        listen,
      );
      document.addEventListener(
        'pointerlockchange',
        () => {
          lift();
          player.keys.clear();
          playing = locked();
          ui.playing(playing);
        },
        listen,
      );

      // Thumbs: on a phone or a tablet from the start, or anywhere from the first touch
      const layer = document.querySelector<HTMLElement>('#touch')!;
      const thumbsOn = () => {
        if (touching) return;
        touching = true;
        ui.touched();
        layer.hidden = false;
        thumbs = touchOf.create(layer, {
          move(right, forward) {
            player.stick.splice(0, 2, right, forward);
            if (right || forward) used('walk');
          },
          turn: (dx, dy) => player.turn(dx, dy),
          hold: (code, down) => (down ? player.keys.add(code) : player.keys.delete(code)),
          use,
          lift,
          run: (code) => press(code),
        });
        layer.addEventListener(
          'pointerdown',
          () => {
            if (playing) return;
            playing = true;
            ui.playing(true);
            // A phone plays best filling the screen, sideways; either may be refused
            document.documentElement.requestFullscreen?.().catch(() => {});
          },
          { ...listen, capture: true },
        );
      };
      if (matchMedia('(pointer: coarse)').matches) thumbsOn();
      canvas.addEventListener('pointerdown', (event) => event.pointerType === 'touch' && thumbsOn(), listen);

      return {
        destroy() {
          abort.abort();
          thumbs?.destroy();
          if (locked()) document.exitPointerLock();
        },
      };
    },

    onFrame({ scene, root }, frame) {
      // A day begins at dawn; each wisp caught is counted
      const { hour } = scene.day;
      if (hour >= DAWN && dawned < DAWN) ui.tell(`Day ${++days}`);
      dawned = hour;
      if (scene.wisps.found > wisps) {
        wisps = scene.wisps.found;
        ui.tell(wisps === 1 ? 'A wisp' : `${wisps} wisps`);
      }

      // What the body does now, for the hints: wings and flight counted as they start, a dive once a glide
      const body = scene.player;
      const sinking = (lastY - body.position[1]) / Math.max(frame.dt, 1e-4);
      lastY = body.position[1];
      if (body.gliding && !was.gliding) used('wings');
      if (body.flying && !was.flying) used('fly');
      const dived = body.gliding && (was.dived || body.tuck > 0.5);
      if (dived && !was.dived) used('dive');
      was = { gliding: body.gliding, flying: body.flying, dived };
      const falling = !body.grounded && !body.gliding && !body.flying && !body.swimming && sinking > 5;
      const { prompt, step } = hints.update(frame.dt, {
        playing,
        aiming: body.aim.found,
        falling,
        gliding: body.gliding,
        flying: body.flying,
        dusk: hour >= DUSK[0] && hour < DUSK[1],
        touch: touching,
      });
      if (frame.index % 3 === 0) {
        const untried = hints.untried(touching);
        ui.hint(prompt, step, untried, hints.finished);
        ui.hour(hour, days);
        thumbs?.update(body.flying ? 'flight' : body.gliding ? 'wings' : falling ? 'fall' : 'foot', untried);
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
        for (const tick of brushes.ticks(frame.dt, scene.selected)) {
          session!.act('brush', undefined, tick);
          brushes.apply(tick);
        }
      }
      if (session!.on) {
        const stopped = session!.frame(frame);
        if (stopped) said = { words: stopped, until: performance.now() + 8000 };
      } else session!.now = frame.time;
      if (frame.index % 15 !== 0) return;
      const { player } = scene;
      const speed = player.flying ? Math.round(player.speed) : 0;
      if (speed !== flown.speed) flown = { speed, until: performance.now() + 2500 };
      const flight = speed > 0 && (stats || performance.now() < flown.until) ? `${speed} cells/s · ` : '';
      const recording = session!.on ? `● REC ${clockOf(session!.seconds / 60)} · ` : '';
      const note = performance.now() < said.until ? `${said.words} · ` : '';
      const { frozen } = scene;
      const editing = brushes.on
        ? `${brushes.describe()}${frozen.water ? ' · ❄ water' : ''}${frozen.hour ? ' · ❄ hour' : ''} · `
        : `${frozen.water ? '❄ water · ' : ''}${frozen.hour ? '❄ hour · ' : ''}`;
      readout.hidden = !stats && !recording && !note && !editing && !flight;
      if (!load) {
        readout.textContent = `${recording}${note}${flight}${editing}`.slice(0, -3);
        return;
      }

      const { compiled, cpu, faces, lost, cache, budgeted } = scene.stats();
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
        `${recording}${note}${flight}${editing}${x}, ${y}, ${z} · U ${upscale === 1 ? 'full size' : `drawn 1/${upscale}`}${budgeted === undefined ? '' : `, ${Math.round(budgeted * 100)}% for the budget`} · ${clockOf(scene.day.hour)} · ${total.toLocaleString('en')} faces` +
        `${dropped > 0 ? `, ${dropped.toLocaleString('en')} lost` : ''}` +
        `${cache?.refused ? ` · ${cache.refused.toLocaleString('en')} far columns kept their last shape, the run store full` : ''} · ` +
        `${cpu.toFixed(2)} ms CPU${loaded}`;
    },

    onError(error) {
      readout.hidden = false;
      readout.textContent = String(error);
    },
  },
);
