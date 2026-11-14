import * as web from '@typegpu/kit/web';
import { PATTERNS } from './faces.ts';
import { createScene } from './scene.ts';
import * as uiOf from './ui.ts';

const MOVES = ['KeyW', 'KeyA', 'KeyS', 'KeyD', 'Space', 'ShiftLeft', 'ShiftRight'];

const canvas = document.querySelector('canvas')!;
const readout = document.querySelector<HTMLElement>('#readout')!;
const query = new URLSearchParams(location.search);
/**
 * With `?profile`: the GPU debug panel, a 2560 by 1440 picture, or as `?profile=3456x2234` gives,
 * the stage on `window.loam`, and `window.loamTime()`, which times the frame and the main pass's
 * parts in the views `measure.ts` names and resolves with the lines it measured.
 */
const profiling = query.has('profile');
const [profiledWidth = 2560, profiledHeight = 1440] = (query.get('profile') || '2560x1440').split('x').map(Number);
readout.hidden = !profiling && !query.has('stats');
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

web.host(
  createScene,
  { blocks },
  {
    canvas,
    optionalFeatures: ['indirect-first-instance', 'timestamp-query'],
    size: profiling ? { width: profiledWidth, height: profiledHeight } : undefined,

    attach(stage) {
      const { scene } = stage;
      load.scene = performance.now();
      if (profiling && watching && timing) {
        Object.assign(window, { loam: stage, loamLoad: load, loamTime: (options?: Parameters<typeof timing.timeViews>[2]) => timing.timeViews(scene, watching, options) });
      }
      // With `?parts` the main pass is a pass per part, so the GPU debug panel's measure times them apart
      scene.splitMain(query.has('parts'));
      const abort = new AbortController();
      const listen = { signal: abort.signal };
      const locked = () => document.pointerLockElement === canvas;

      canvas.addEventListener(
        'mousedown',
        (event) => {
          if (!locked()) void canvas.requestPointerLock();
          else if (event.button === 0) scene.dig();
          else if (event.button === 2) scene.place();
        },
        listen,
      );
      canvas.addEventListener('contextmenu', (event) => event.preventDefault(), listen);
      document.addEventListener(
        'mousemove',
        (event) => {
          if (locked()) scene.player.turn(event.movementX, event.movementY);
        },
        listen,
      );
      document.addEventListener(
        'keydown',
        (event) => {
          if (!locked()) return;
          if (MOVES.includes(event.code)) {
            event.preventDefault();
            scene.player.keys.add(event.code);
          }
          if (event.repeat) return;
          if (event.code === 'KeyF') scene.player.toggleFlying();
          if (event.code === 'KeyT') scene.day.skip();
          if (event.code === 'KeyL') scene.toggleLevels();
          if (event.code === 'KeyV') ui.tell(scene.toggleSmooth() ? 'TAA on' : 'TAA off');
          if (event.code === 'KeyG') scene.throwCharge();
          if (event.code === 'KeyB') scene.setCharge();
          if (event.code === 'KeyQ') scene.raise();
          if (event.code === 'KeyR') scene.spring();
          const kind = Number(event.key);
          if (kind >= 1 && kind <= 7) {
            scene.select(kind);
            ui.select(kind);
          }
        },
        listen,
      );
      document.addEventListener('keyup', (event) => scene.player.keys.delete(event.code), listen);
      window.addEventListener('blur', () => scene.player.keys.clear(), listen);
      document.addEventListener(
        'pointerlockchange',
        () => {
          scene.player.keys.clear();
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
      if (frame.index % 15 !== 0) return;

      const { compiled, cpu, faces, lost } = scene.stats();
      const [x, y, z] = scene.player.position.map((along) => along.toFixed(0));
      const total = faces.reduce((sum, count) => sum + count, 0);
      const dropped = lost.reduce((sum, count) => sum + count, 0);
      const loaded =
        frame.time < 12 && load.world > 0 && load.mirror > 0
          ? ` · loaded in ${load.world.toFixed(0)} ms: script ${load.script.toFixed(0)}, ` +
            `pipelines ${compiled.toFixed(0)}, world ${(load.world - load.scene).toFixed(0)}, ` +
            `mirror ${(load.mirror - load.scene).toFixed(0)}`
          : '';
      readout.textContent =
        `${x}, ${y}, ${z} · ${clockOf(scene.day.hour)} · ${total.toLocaleString('en')} faces` +
        `${dropped > 0 ? `, ${dropped.toLocaleString('en')} lost` : ''} · ` +
        `${cpu.toFixed(2)} ms CPU${loaded}`;
    },

    onError(error) {
      readout.hidden = false;
      readout.textContent = String(error);
    },
  },
);
