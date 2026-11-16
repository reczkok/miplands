import type { Frame } from '@typegpu/kit';
import type { Tick } from './brushes.ts';
import { facing } from './player.ts';
import { SPAWN, type Loam } from './scene.ts';

/**
 * A session's record for tests to replay: the eye's path frame by frame and every act on the
 * world with the state it was done from, saved as one JSON file. Acts are kept from the page's
 * load whether or not a recording runs, so a file holds all that changed the world; the path is
 * kept only while recording.
 */

/** What each frame of the path holds, in order. */
export const FIELDS = [
  'time',
  'dt',
  'eyeX',
  'eyeY',
  'eyeZ',
  'lookX',
  'lookY',
  'lookZ',
  'playerX',
  'playerY',
  'playerZ',
  'playerYaw',
  'playerPitch',
  'flying',
  'flight',
  'flightYaw',
  'flightPitch',
  'originX',
  'originZ',
  'hour',
] as const;
/** The longest recording, in seconds, and the most frames it keeps, at up to 240 a second. */
export const LONGEST = 600;
const ROOM = LONGEST * 240;

/**
 * The acts on the world `scene.ts` offers, and the toggles that change the picture, by the name of
 * the scene's method that does each; brush mode's by the name of its own: a tick of a stroke, the
 * stroke's end, undo and redo.
 */
export type Act =
  | 'dig'
  | 'place'
  | 'throwCharge'
  | 'setCharge'
  | 'throwBig'
  | 'raise'
  | 'spring'
  | 'select'
  | 'skip'
  | 'toggleFlight'
  | 'toggleFlying'
  | 'toggleUpscale'
  | 'toggleSmooth'
  | 'toggleLevels'
  | 'freezeWater'
  | 'freezeHour'
  | 'toggleBrushes'
  | 'brush'
  | 'lift'
  | 'undo'
  | 'redo';

/** An act with the frame's time and the state it was done from: a replay puts the state back and calls the same method. */
export interface Done {
  act: Act;
  /** Seconds since the page's first frame, and the frame's index. */
  time: number;
  frame: number;
  /** Whether a recording ran when it was done. */
  recorded: boolean;
  kind?: number;
  /** A brush's tick, which a replay applies as it is, at its own target. */
  brush?: Tick;
  hour: number;
  selected: number;
  player: { position: number[]; eye: number[]; yaw: number; pitch: number; velocity: number[]; flying: boolean; gliding: boolean };
  flight: { position: number[]; yaw: number; pitch: number } | null;
  aim: { found: boolean; x: number; y: number; z: number; nx: number; ny: number; nz: number };
  /** Where a throw leaves from and the way it goes, as the scene takes them. */
  from: number[];
  along: number[];
}

export function create(scene: Loam, page: { width: () => number; height: () => number; upscale: () => number }) {
  const done: Done[] = [];
  let path: Float64Array | undefined;
  let frames = 0;
  let started: { time: number; frame: number; at: string; state: Record<string, unknown> } | undefined;

  const round = (value: number) => Math.round(value * 1e4) / 1e4;
  const view = () => {
    const { flight, player } = scene;
    return flight
      ? { from: [...flight.position], along: facing(flight.yaw, -flight.pitch) }
      : { from: [...player.eye], along: facing(player.yaw, player.pitch) };
  };

  function save(why: string) {
    const stamp = new Date();
    const pad = (n: number) => String(n).padStart(2, '0');
    const name = `loam-session-${stamp.getFullYear()}-${pad(stamp.getMonth() + 1)}-${pad(stamp.getDate())}-${pad(stamp.getHours())}${pad(stamp.getMinutes())}${pad(stamp.getSeconds())}.json`;
    const data: number[] = [];
    for (let i = 0; i < frames * FIELDS.length; i++) data.push(round(path![i]!));
    const file = {
      version: 1,
      saved: stamp.toISOString(),
      stopped: why,
      notes: [
        'The terrain is the same on every load: it has no seed. Math.random moves sprays, embers and the Cinderknolls only.',
        'acts holds every act since the page loaded, before the recording too; each carries the state it was done from.',
        'Time always runs: the hour moves on by each frame’s dt.',
      ],
      start: { ...started, spawn: SPAWN },
      fields: FIELDS,
      frames,
      path: data,
      acts: done,
    };
    const link = document.createElement('a');
    link.href = URL.createObjectURL(new Blob([JSON.stringify(file)], { type: 'application/json' }));
    link.download = name;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 10_000);
    path = undefined;
    started = undefined;
    return name;
  }

  return {
    /** Whether a recording runs. */
    on: false,
    /** The frame acts are noted at: the host sets it each frame while no recording runs. */
    now: { time: 0, index: 0 } as Pick<Frame, 'time' | 'index'>,

    /** Notes an act just before the scene does it. */
    act(act: Act, kind?: number, brush?: Tick) {
      const { player, flight, day } = scene;
      const { aim } = player;
      done.push({
        act,
        time: round(this.now.time),
        frame: this.now.index,
        recorded: this.on,
        kind,
        brush,
        hour: round(day.hour),
        selected: scene.selected,
        player: {
          position: [...player.position],
          eye: [...player.eye],
          yaw: player.yaw,
          pitch: player.pitch,
          velocity: [...player.velocity],
          flying: player.flying,
          gliding: player.gliding,
        },
        flight: flight ? { position: [...flight.position], yaw: flight.yaw, pitch: flight.pitch } : null,
        aim: { found: aim.found, x: aim.x, y: aim.y, z: aim.z, nx: aim.nx, ny: aim.ny, nz: aim.nz },
        ...view(),
      });
    },

    /** Starts a recording, or stops it and saves the file; says what it did. */
    toggle(): string {
      if (this.on) {
        this.on = false;
        return `Saved ${save('by the key')}`;
      }
      const { player, flight, day, terrain } = scene;
      path = new Float64Array(ROOM * FIELDS.length);
      frames = 0;
      started = {
        time: this.now.time,
        frame: this.now.index,
        at: new Date().toISOString(),
        state: {
          hour: day.hour,
          timeRuns: true,
          player: { position: [...player.position], yaw: player.yaw, pitch: player.pitch, flying: player.flying, gliding: player.gliding },
          flight: flight ? { position: [...flight.position], yaw: flight.yaw, pitch: flight.pitch } : null,
          selected: scene.selected,
          origin: [terrain.origins[0]!.x, terrain.origins[0]!.y],
          page: { width: page.width(), height: page.height(), devicePixelRatio: window.devicePixelRatio, upscale: page.upscale() },
          query: location.search,
          url: location.pathname,
        },
      };
      this.on = true;
      return 'Recording';
    },

    /** Notes the frame's time, and while recording the eye's place; says why a recording stopped by itself. */
    frame(frame: Frame): string | undefined {
      this.now = frame;
      if (!this.on) return;
      const { player, flight, day, terrain } = scene;
      const base = frames * FIELDS.length;
      const row = path!;
      const yaw = flight ? flight.yaw : player.yaw;
      const pitch = flight ? -flight.pitch : player.pitch;
      row[base] = frame.time;
      row[base + 1] = frame.dt;
      if (flight) row.set(flight.position, base + 2);
      else row.set(player.position, base + 2);
      if (!flight) row[base + 3]! += player.eyeHeight;
      row[base + 5] = -Math.sin(yaw) * Math.cos(pitch);
      row[base + 6] = Math.sin(pitch);
      row[base + 7] = -Math.cos(yaw) * Math.cos(pitch);
      row.set(player.position, base + 8);
      row[base + 11] = player.yaw;
      row[base + 12] = player.pitch;
      row[base + 13] = Number(player.flying);
      row[base + 14] = Number(flight !== undefined);
      row[base + 15] = flight?.yaw ?? 0;
      row[base + 16] = flight?.pitch ?? 0;
      row[base + 17] = terrain.origins[0]!.x;
      row[base + 18] = terrain.origins[0]!.y;
      row[base + 19] = day.hour;
      frames++;
      if (frames < ROOM && frame.time - started!.time < LONGEST) return;
      this.on = false;
      return `Recording stopped at ${LONGEST / 60} minutes: saved ${save(`at ${LONGEST / 60} minutes`)}`;
    },

    /** Seconds recorded so far. */
    get seconds() {
      return started ? this.now.time - started.time : 0;
    },
  };
}
