import { gltf } from '@typegpu/kit';
import * as fireOf from './fire.ts';
import * as web from '@typegpu/kit/web';
import { Kind } from './cells.ts';
import { facing } from './player.ts';
import { PATTERNS } from './faces.ts';
import { PARTS } from './people.ts';
import { createScene, QUALITY, UPSCALE } from './scene.ts';
import * as sessionOf from './session.ts';
import * as tarnOf from './tarn.ts';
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

const ui = await uiOf.create(blocks);
ui.select(Kind.soil);
/** With `?light`: the First Light toy, and its corner: the wisps carried as pips, a note, and the one prompt needed now. */
const lightToy = query.has('light');

/** With `?light&town`: a hamlet by the first monument, its people Kenney's characters; `&look=depth-a,wear,…` turns on look variants. */
const town = lightToy && query.has('town');
const characters = town
  ? {
      models: await Promise.all(
        ['a', 'b', 'c', 'e', 'f', 'i', 'k', 'm', 'n', 'q'].map((name) =>
          gltf.load(`${import.meta.env.BASE_URL}town/characters/character-${name}.glb`, { parts: PARTS }),
        ),
      ),
    }
  : undefined;
const corner = document.createElement('p');
corner.style.cssText = 'position:fixed;top:10px;right:14px;margin:0;font-size:15px;line-height:1.5;text-align:right;white-space:pre;pointer-events:none;color:#fff;text-shadow:0 1px 3px #000';
const pips = corner.appendChild(document.createElement('span'));
pips.style.cssText = 'display:block;letter-spacing:4px;font-size:18px';
const noted = corner.appendChild(document.createElement('span'));
noted.style.display = 'block';
const needed = corner.appendChild(document.createElement('span'));
needed.style.display = 'block';
if (lightToy) document.body.append(corner);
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
  { ...quality, blocks, upscale, stats, treeBench: query.get('bench') === 'trees', light: lightToy, town, characters, fire: query.has('fire'), water: town && query.has('water'), found: town && query.has('found'), looks: query.get('look')?.split(',') ?? [], tell: (words: string) => ui.tell(words) },
  {
    canvas,
    optionalFeatures: ['indirect-first-instance', 'timestamp-query'],
    size: profiling ? { width: profiledWidth, height: profiledHeight } : undefined,

    attach(stage) {
      const { scene } = stage;
      if (load) load.scene = performance.now();
      const recorder = sessionOf.create(scene, { width: () => canvas.clientWidth, height: () => canvas.clientHeight, upscale: () => upscale });
      session = recorder;
      if (query.has('debug') || scene.light) Object.assign(window, { loam: stage });
      if (profiling && watching && timing) {
        Object.assign(window, { loam: stage, loamLoad: load, loamTime: (options?: Parameters<typeof timing.timeViews>[2]) => timing.timeViews(scene, watching, options) });
      }
      const abort = new AbortController();
      const listen = { signal: abort.signal };
      const locked = () => document.pointerLockElement === canvas;

      const { brushes } = scene;
      /** The land the view meets within 800 cells, as a star would strike it. */
      const landAhead = () => {
        const { player, terrain } = scene;
        const way = facing(player.yaw, player.pitch);
        const eye = player.eye;
        for (let out = 4; out < 800; out += 2) {
          const [x, y, z] = [eye[0] + way[0] * out, eye[1] + way[1] * out, eye[2] + way[2] * out];
          const ground = terrain.heightAt(x, z);
          if (ground !== undefined && y <= ground) return [Math.floor(x) + 0.5, ground, Math.floor(z) + 0.5];
        }
        return undefined;
      };
      const lift = () => {
        if (!brushes.stroking) return;
        recorder.act('lift');
        brushes.lift();
      };
      // ?speed=N runs the hour and the town N times faster from the start; [ and ] halve and double it
      scene.pace = Number(query.get('speed') ?? 1) || 1;
      const actions: Record<string, [sessionOf.Act, () => void] | undefined> = {
        KeyF: ['toggleFlying', () => scene.player.toggleFlying()],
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
      canvas.addEventListener(
        'mousedown',
        (event) => {
          if (!locked()) void canvas.requestPointerLock();
          else if (brushes.on) {
            if (event.button === 0 || event.button === 2) brushes.press(event.button === 2);
          } else if (event.button === 0) {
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
          if (locked()) scene.player.turn(event.movementX, event.movementY);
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
          if (!scene.player.flying) return;
          event.preventDefault();
          scene.player.scroll(event.deltaY);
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
          if (MOVES.includes(event.code)) {
            event.preventDefault();
            scene.player.keys.add(event.code);
          }
          if (event.repeat) return;
          const { light } = scene;
          if (light && !brushes.on) {
            // The toy's keys: E relays, held X the sight, N the dawn, C the star's core, Y a star
            if (event.code === 'KeyE') return light.use();
            if (event.code === 'KeyX') return light.sight(true);
            if (event.code === 'KeyC') return scene.founding?.haul() || light.haul();
            // A debug key while the owner picks how a monument stands up: . hands over a star's core
            if (event.code === 'Period') return light.hand();
            // Toy 6's key: 9 has the town offer its gable now, rather than once it has grown to it
            if (scene.founding && event.code === 'Digit9') return ui.tell(scene.founding.offer() ? 'The town offers a gable' : 'No town to offer yet');
            if (event.code === 'KeyY') {
              if (!light.star()) ui.tell('No star can fall now');
              return scene.settle();
            }
            if (event.code === 'KeyN') {
              light.dawn();
              return scene.settle();
            }
            // The fire's keys: K a star onto the land the view meets, I the fire ten times faster
            const { fire } = scene;
            if (fire && event.code === 'KeyK') {
              const at = landAhead();
              if (!at || !light.star(at)) ui.tell('No star can fall now');
              return scene.settle();
            }
            if (fire && event.code === 'KeyI') {
              fire.fast = !fire.fast;
              return ui.tell(fire.fast ? 'Fire ×10' : 'Fire at its own pace');
            }
            // The tarn's key: 0 drops a star into the tarn, to swell it
            const { tarn } = scene;
            if (tarn && event.code === 'Digit0') {
              const { lake, water } = tarnOf.STAGE;
              if (!tarn.standing || !light.star([lake.x, water, lake.z])) ui.tell('No star can fall now');
              return scene.settle();
            }
          }
          if (event.code === 'BracketLeft' || event.code === 'BracketRight') {
            scene.pace = Math.min(64, scene.pace * (event.code === 'BracketRight' ? 2 : 0.5));
            return ui.tell(scene.pace === 1 ? 'Time at its own pace' : `Time ×${scene.pace}`);
          }
          const command = actions[event.code];
          if (command) {
            const [act, run] = command;
            recorder.act(act);
            run();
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
          if (kind >= Kind.soil && kind <= Kind.leaf) {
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
          if (event.code === 'KeyX') scene.light?.sight(false);
        },
        listen,
      );
      window.addEventListener(
        'blur',
        () => {
          lift();
          scene.player.keys.clear();
        },
        listen,
      );
      document.addEventListener(
        'pointerlockchange',
        () => {
          lift();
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
        ui.tell(scene.light ? 'A wisp' : wisps === 1 ? 'A wisp' : `${wisps} wisps`);
      }
      if (scene.light && frame.index % 10 === 0) {
        pips.textContent = '•'.repeat(scene.light.wisps);
        noted.textContent = scene.light.note;
        needed.textContent = scene.founding?.prompt || scene.light.prompt;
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
          // A lane cut or laid in stone breaks the fire's way
          if (scene.fire && tick.brush !== 'smooth' && (tick.inverse || !fireOf.burns(tick.kind))) scene.fire.clear([tick.target.x, tick.target.y, tick.target.z], tick.radius);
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

      const { compiled, cpu, faces, lost, cache } = scene.stats();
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
        `${recording}${note}${flight}${editing}${x}, ${y}, ${z} · U ${upscale === 1 ? 'full size' : `drawn 1/${upscale}`} · ${clockOf(scene.day.hour)} · ${total.toLocaleString('en')} faces` +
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
