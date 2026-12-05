import type { Frame } from '@typegpu/kit';
import type { Tick } from './brushes.ts';
import type { Aim, Command, Loam } from './scene.ts';

/**
 * A session's record for tests to replay: the eye's path frame by frame and every act on the
 * world with the state it was done from, saved as one JSON file. The page makes one under the
 * developer switch, which keeps acts from the load whether or not a recording runs, so a file holds
 * all that changed the world; the path is kept only while recording.
 */

/** What each frame of the path holds, in order. */
export const FIELDS = [
  'time',
  'dt',
  'eyeX',
  'eyeY',
  'eyeZ',
  'playerX',
  'playerY',
  'playerZ',
  'playerYaw',
  'playerPitch',
  'flying',
  'hour',
  'falls',
  'fallsLost',
  'awake',
  'played',
] as const;
/** The longest recording, in seconds, and the most frames it keeps, at up to 240 a second. */
const LONGEST = 600;
const ROOM = LONGEST * 240;

/**
 * The toggles that change the picture or the hour, the hotbar's choice and the brushes' switch, by
 * the name of the scene's method that does each: a replay calls the same method.
 */
export type Act = 'select' | 'skip' | 'toggleFlying' | 'toggleUpscale' | 'toggleSmooth' | 'toggleLevels' | 'freezeWater' | 'freezeHour' | 'toggleBrushes';

/** The acts on the world older files hold in place of commands, which a replay resolves at their recorded aim. */
export type Aimed = 'dig' | 'place' | 'throwCharge' | 'setCharge' | 'throwBig' | 'spring' | 'brush' | 'lift' | 'undo' | 'redo';

/** The frame's time and the stance a record was made from, which a replay puts back first. */
export interface Stance {
  time: number;
  /** Whether a recording ran when it was made. */
  recorded: boolean;
  selected: number;
  player: { position: number[]; yaw: number; pitch: number; flying: boolean };
}

/** An act, or in older files an act on the world with the aim it was done at and a brush's tick. */
export interface Done extends Stance {
  act: Act | Aimed;
  kind?: number;
  brush?: Tick;
  aim?: Aim;
}

/** A command the world accepted, with its target resolved: a replay applies it as it is and never aims again. */
export type Given = Stance & Command & { id: number; outcome: 'accepted' };

interface Start {
  time: number;
  state: { query: string; page: { width: number; height: number; devicePixelRatio: number; upscale: number } };
}

export interface Session {
  start: Start;
  fields: typeof FIELDS;
  frames: number;
  path: number[];
  /** The acts and commands in the order they were made. */
  acts: (Done | Given)[];
}

export function create(scene: Loam, page: { width: () => number; height: () => number; upscale: () => number }) {
  const done: (Done | Given)[] = [];
  /** The commands accepted so far, which number them. */
  let given = 0;
  let path: Float64Array | undefined;
  let frames = 0;
  let started: Start | undefined;

  const round = (value: number) => Math.round(value * 1e4) / 1e4;

  /** The stance a record is made from now. */
  const stance = ({ now, on }: { now: number; on: boolean }): Stance => {
    const { player } = scene;
    return {
      time: round(now),
      recorded: on,
      selected: scene.selected,
      player: { position: [...player.position], yaw: player.yaw, pitch: player.pitch, flying: player.flying },
    };
  };

  function save() {
    const stamp = new Date();
    const pad = (n: number) => String(n).padStart(2, '0');
    const name = `loam-session-${stamp.getFullYear()}-${pad(stamp.getMonth() + 1)}-${pad(stamp.getDate())}-${pad(stamp.getHours())}${pad(stamp.getMinutes())}${pad(stamp.getSeconds())}.json`;
    const data: number[] = [];
    for (let i = 0; i < frames * FIELDS.length; i++) data.push(round(path![i]!));
    const file: Session = {
      start: started!,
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
    /** The acts and commands noted so far, in order. */
    acts: done as readonly (Done | Given)[],
    /** The frame acts are noted at: the host sets it each frame while no recording runs. */
    now: 0,

    /** Notes an act just before the scene does it. */
    act(act: Act, kind?: number) {
      done.push({ act, kind, ...stance(this) });
    },

    /** Notes a command the world accepted. */
    command(command: Command) {
      done.push({ ...command, id: ++given, outcome: 'accepted', ...stance(this) });
    },

    /** Starts a recording, or stops it and saves the file; says what it did. */
    toggle(): string {
      if (this.on) {
        this.on = false;
        return `Saved ${save()}`;
      }
      path = new Float64Array(ROOM * FIELDS.length);
      frames = 0;
      started = {
        time: this.now,
        state: {
          page: { width: page.width(), height: page.height(), devicePixelRatio: window.devicePixelRatio, upscale: page.upscale() },
          query: location.search,
        },
      };
      this.on = true;
      return 'Recording';
    },

    /** Notes the frame's time, and while recording the eye's place; says why a recording stopped by itself. */
    frame(frame: Frame): string | undefined {
      this.now = frame.time;
      if (!this.on) return;
      const { player, day } = scene;
      const base = frames * FIELDS.length;
      const row = path!;
      const { yaw, pitch } = player;
      row[base] = frame.time;
      row[base + 1] = frame.dt;
      row.set(player.eye, base + 2);
      row.set(player.position, base + 5);
      row[base + 8] = yaw;
      row[base + 9] = pitch;
      row[base + 10] = Number(player.flying);
      row[base + 11] = day.hour;
      // What the falls drew, so a recording shows where they went missing
      const { falls } = scene.stats();
      row[base + 12] = falls.listed;
      row[base + 13] = falls.lost;
      row[base + 14] = falls.awake;
      // The gameplay seconds the frame advanced, which a frame over `CATCHUP` long cuts short
      row[base + 15] = scene.clock.dt;
      frames++;
      if (frames < ROOM && frame.time - started!.time < LONGEST) return;
      this.on = false;
      return `Recording stopped at ${LONGEST / 60} minutes: saved ${save()}`;
    },

    /** Seconds recorded so far. */
    get seconds() {
      return started ? this.now - started.time : 0;
    },
  };
}
