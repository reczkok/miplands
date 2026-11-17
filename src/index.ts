import * as web from '@typegpu/kit/web';
import { PATTERNS } from './faces.ts';
import type * as flightOf from './flight.ts';
import { createScene, UPSCALE } from './scene.ts';
import * as sessionOf from './session.ts';
import * as uiOf from './ui.ts';

const MOVES = ['KeyW', 'KeyA', 'KeyS', 'KeyD', 'Space', 'ShiftLeft', 'ShiftRight'];
/** The free flight's keys, by the way each flies. */
const FLIGHT: Record<string, flightOf.Held> = {
  KeyW: 'forward',
  KeyS: 'back',
  KeyA: 'left',
  KeyD: 'right',
  Space: 'up',
  KeyE: 'up',
  KeyQ: 'down',
  ShiftLeft: 'fast',
  ShiftRight: 'fast',
};

/** The keys that act on the world or the view, as the session records them. */
const ACTS: Record<string, sessionOf.Act> = {
  KeyF: 'toggleFlying',
  KeyC: 'toggleFlight',
  KeyT: 'skip',
  KeyG: 'throwCharge',
  KeyB: 'setCharge',
  KeyM: 'throwBig',
  KeyQ: 'raise',
  KeyR: 'spring',
  KeyU: 'toggleUpscale',
  KeyV: 'toggleSmooth',
  KeyL: 'toggleLevels',
  KeyN: 'freezeWater',
  KeyJ: 'freezeHour',
  Tab: 'toggleBrushes',
};

const canvas = document.querySelector('canvas')!;
const readout = document.querySelector<HTMLElement>('#readout')!;
const query = new URLSearchParams(location.search);
/**
 * With `?profile`: the GPU debug panel, a 2560 by 1440 picture, or as `?profile=3456x2234` gives,
 * the stage on `window.loam`, and `window.loamTime()`, which times the frame and the main pass's
 * parts in the views `measure.ts` names and resolves with the lines it measured.
 */
const profiling = query.has('profile');
/** How many times smaller per side the world is drawn than shown: full size while profiling, so timings hold. */
let upscale = profiling ? 1 : UPSCALE;
const [profiledWidth = 2560, profiledHeight = 1440] = (query.get('profile') || '2560x1440').split('x').map(Number);
const stats = profiling || query.has('stats');
readout.hidden = !stats;
/** When each part of the load ended, in milliseconds since the navigation. */
const load = { script: performance.now(), scene: 0, world: 0, mirror: 0 };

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

const ui = await uiOf.create(blocks);
ui.select(1);
/** The hour a day begins, the days begun, the hour last frame and the wisps told of. */
const DAWN = 6;
let days = 1;
let dawned = Number.NaN;
let wisps = 0;
/** The session's record, which `O` starts and stops, and what the readout says of it until when. */
let session: ReturnType<typeof sessionOf.create> | undefined;
let said = { words: '', until: 0 };

web.host(
  createScene,
  { blocks, upscale, tell: (words: string) => ui.tell(words) },
  {
    canvas,
    optionalFeatures: ['indirect-first-instance', 'timestamp-query'],
    size: profiling ? { width: profiledWidth, height: profiledHeight } : undefined,

    attach(stage) {
      const { scene } = stage;
      load.scene = performance.now();
      const recorder = sessionOf.create(scene, { width: () => canvas.clientWidth, height: () => canvas.clientHeight, upscale: () => upscale });
      session = recorder;
      // With `?debug`, the stage and the session's record on `window`, for scripts that drive or replay a session
      if (query.has('debug')) Object.assign(window, { loam: stage, loamSession: recorder });
      if (profiling && watching && timing) {
        Object.assign(window, { loam: stage, loamLoad: load, loamTime: (options?: Parameters<typeof timing.timeViews>[2]) => timing.timeViews(scene, watching, options) });
      }
      // With `?parts` the main pass is a pass per part, so the GPU debug panel's measure times them apart
      scene.splitMain(query.has('parts'));
      const abort = new AbortController();
      const listen = { signal: abort.signal };
      const locked = () => document.pointerLockElement === canvas;

      const { brushes } = scene;
      const lift = () => {
        if (!brushes.stroking) return;
        recorder.act('lift');
        brushes.lift();
      };
      canvas.addEventListener(
        'mousedown',
        (event) => {
          if (!locked()) void canvas.requestPointerLock();
          else if (brushes.on) {
            if (event.button === 0 || event.button === 2) brushes.press(event.button === 2);
          } else if (scene.flight) return;
          else if (event.button === 0) {
            recorder.act('dig');
            scene.dig();
          } else if (event.button === 2) {
            recorder.act('place');
            scene.place();
          }
        },
        listen,
      );
      document.addEventListener('mouseup', lift, listen);
      canvas.addEventListener('contextmenu', (event) => event.preventDefault(), listen);
      document.addEventListener(
        'mousemove',
        (event) => {
          if (!locked()) return;
          const { flight } = scene;
          if (!flight) scene.player.turn(event.movementX, event.movementY);
          else {
            flight.goal.yaw -= event.movementX * 0.002;
            flight.goal.pitch += event.movementY * 0.002;
          }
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
          if (!scene.flight) return;
          event.preventDefault();
          scene.flight.goal.distance *= Math.exp(event.deltaY * 0.001);
        },
        { ...listen, passive: false },
      );
      document.addEventListener(
        'keydown',
        (event) => {
          if (event.code === 'KeyH' && !event.repeat) ui.keys();
          if (event.code === 'KeyP' && !event.repeat) ui.bare();
          if (event.code === 'KeyO' && !event.repeat) said = { words: recorder.toggle(), until: performance.now() + 4000 };
          if (!locked()) return;
          if (event.code === 'Tab') event.preventDefault();
          const way = FLIGHT[event.code];
          if (scene.flight && way) {
            event.preventDefault();
            scene.flight.hold(way, true);
            return;
          } else if (MOVES.includes(event.code)) {
            event.preventDefault();
            scene.player.keys.add(event.code);
          }
          if (event.repeat) return;
          const act = ACTS[event.code];
          if (act) recorder.act(act);
          if (event.code === 'KeyF') scene.player.toggleFlying();
          if (event.code === 'KeyC') {
            scene.player.keys.clear();
            ui.tell(scene.toggleFlight() ? 'Free flight' : 'Player');
          }
          if (event.code === 'KeyT') scene.day.skip();
          if (event.code === 'KeyL') scene.toggleLevels();
          if (event.code === 'KeyV') ui.tell(scene.toggleSmooth() ? 'TAA on' : 'TAA off');
          if (event.code === 'KeyU') ui.tell((upscale = scene.toggleUpscale()) === 1 ? 'Full size' : `Drawn 1/${upscale}`);
          if (event.code === 'KeyG') scene.throwCharge();
          if (event.code === 'KeyB') scene.setCharge();
          if (event.code === 'KeyM') scene.throwBig();
          if (event.code === 'KeyQ') scene.raise();
          if (event.code === 'KeyR') scene.spring();
          if (event.code === 'KeyN') ui.tell(scene.freezeWater() ? 'Water still' : 'Water runs');
          if (event.code === 'KeyJ') ui.tell(scene.freezeHour() ? 'Hour still' : 'Hour runs');
          if (event.code === 'Tab') {
            lift();
            ui.tell(brushes.toggle() ? 'Brushes' : 'Brushes off');
          }
          if (brushes.on && event.code === 'KeyX') {
            lift();
            ui.tell(brushes.cycle());
          }
          if (brushes.on && event.code === 'KeyZ') {
            lift();
            const redo = event.shiftKey;
            recorder.act(redo ? 'redo' : 'undo');
            if (!(redo ? brushes.redo() : brushes.undo())) ui.tell(redo ? 'Nothing to redo' : 'Nothing to undo');
          }
          const kind = Number(event.key);
          if (kind >= 1 && kind <= 7) {
            recorder.act('select', kind);
            scene.select(kind);
            ui.select(kind);
          }
        },
        listen,
      );
      document.addEventListener(
        'keyup',
        (event) => {
          scene.player.keys.delete(event.code);
          const way = FLIGHT[event.code];
          if (way) scene.flight?.hold(way, false);
        },
        listen,
      );
      window.addEventListener(
        'blur',
        () => {
          lift();
          scene.player.keys.clear();
          scene.flight?.release();
        },
        listen,
      );
      document.addEventListener(
        'pointerlockchange',
        () => {
          lift();
          scene.player.keys.clear();
          scene.flight?.release();
          ui.playing(locked());
        },
        listen,
      );

      return {
        destroy() {
          abort.abort();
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

      if (load.world === 0) {
        load.world = -1;
        void root.device.queue.onSubmittedWorkDone().then(() => (load.world = performance.now()));
      }
      if (load.mirror === 0 && scene.blocks.ready) load.mirror = performance.now();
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
      } else session!.now = frame;
      if (frame.index % 15 !== 0) return;
      const recording = session!.on ? `● REC ${clockOf(session!.seconds / 60)} · ` : '';
      const note = performance.now() < said.until ? `${said.words} · ` : '';
      const { frozen } = scene;
      const editing = brushes.on
        ? `${brushes.describe()}${frozen.water ? ' · ❄ water' : ''}${frozen.hour ? ' · ❄ hour' : ''} · `
        : `${frozen.water ? '❄ water · ' : ''}${frozen.hour ? '❄ hour · ' : ''}`;
      readout.hidden = !stats && !recording && !note && !editing;
      if (!stats) {
        readout.textContent = `${recording}${note}${editing}`.slice(0, -3);
        return;
      }

      const { compiled, cpu, faces, lost, cache } = scene.stats();
      const { flight } = scene;
      const [x, y, z] = (flight?.position ?? scene.player.position).map((along) => along.toFixed(0));
      const total = faces.reduce((sum, count) => sum + count, 0);
      const dropped = lost.reduce((sum, count) => sum + count, 0);
      const loaded =
        frame.time < 12 && load.world > 0 && load.mirror > 0
          ? ` · loaded in ${load.world.toFixed(0)} ms: script ${load.script.toFixed(0)}, ` +
            `pipelines ${compiled.toFixed(0)}, world ${(load.world - load.scene).toFixed(0)}, ` +
            `mirror ${(load.mirror - load.scene).toFixed(0)}`
          : '';
      readout.textContent =
        `${recording}${note}${editing}${x}, ${y}, ${z}${flight ? ` · ${Math.round(flight.speed)} cells/s` : ''} · U ${upscale === 1 ? 'full size' : `drawn 1/${upscale}`} · ${clockOf(scene.day.hour)} · ${total.toLocaleString('en')} faces` +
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
