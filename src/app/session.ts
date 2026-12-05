import type { Frame } from '@typegpu/kit';
import type { Tick } from '../tools/brushes.ts';
import type { Aim, Command, Scene } from './scene.ts';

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
export type Field = (typeof FIELDS)[number];
/** The longest recording, in seconds, and the most frames it keeps, at up to 240 a second. */
const LONGEST = 600;
const ROOM = LONGEST * 240;

/** The toggles that change the picture or the hour, and the brushes' switch, by the name of the scene's method that does each: a replay calls the same method. */
export type Toggle = 'skip' | 'toggleFlying' | 'toggleUpscale' | 'toggleSmooth' | 'toggleLevels' | 'freezeWater' | 'freezeHour' | 'toggleBrushes';
/** The hotbar's choice and the toggles. */
export type Act = 'select' | Toggle;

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

/** Fields another kind of act holds, absent from this one. */
type Without<Keys extends string> = { [Key in Keys]?: never };

/** An act: the hotbar's choice with its block, a toggle, or in older files an act on the world with the aim it was done at and a brush's tick. */
export type Done = Stance &
  (({ act: 'select'; kind: number } & Without<'brush' | 'aim'>) | ({ act: Toggle } & Without<'kind' | 'brush' | 'aim'>) | { act: Aimed; kind?: number; brush?: Tick; aim?: Aim });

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

const round = (value: number) => Math.round(value * 1e4) / 1e4;

/** The file name a recording saves under, stamped with when it stopped. */
function fileName(stamp = new Date()) {
  const pad = (n: number) => String(n).padStart(2, '0');
  return `miplands-session-${stamp.getFullYear()}-${pad(stamp.getMonth() + 1)}-${pad(stamp.getDate())}-${pad(stamp.getHours())}${pad(stamp.getMinutes())}${pad(stamp.getSeconds())}.json`;
}

export function create(scene: Scene, page: { width: () => number; height: () => number; upscale: () => number }) {
  const done: (Done | Given)[] = [];
  /** The commands accepted so far, which number them. */
  let given = 0;
  let path: Float64Array | undefined;
  let frames = 0;
  let started: Start | undefined;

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

  /** The frame's row of the path, each field by name. */
  const rowOf = (frame: Frame): Record<Field, number> => {
    const { player, day } = scene;
    const [eyeX, eyeY, eyeZ] = player.eye;
    const [playerX, playerY, playerZ] = player.position;
    // What the falls drew, so a recording shows where they went missing
    const { falls } = scene.stats();
    return {
      time: frame.time,
      dt: frame.dt,
      eyeX,
      eyeY,
      eyeZ,
      playerX,
      playerY,
      playerZ,
      playerYaw: player.yaw,
      playerPitch: player.pitch,
      flying: Number(player.flying),
      hour: day.hour,
      falls: falls.listed,
      fallsLost: falls.lost,
      awake: falls.awake,
      // The gameplay seconds the frame advanced, which a frame over `CATCHUP` long cuts short
      played: scene.clock.dt,
    };
  };

  function save() {
    const name = fileName();
    const file: Session = {
      start: started!,
      fields: FIELDS,
      frames,
      path: Array.from(path!.subarray(0, frames * FIELDS.length), round),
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

    /** Notes the hotbar's choice just before the scene makes it. */
    select(kind: number) {
      done.push({ act: 'select', kind, ...stance(this) });
    },

    /** Notes a toggle just before the scene does it. */
    act(act: Toggle) {
      done.push({ act, ...stance(this) });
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
      const row = rowOf(frame);
      path!.set(
        FIELDS.map((field) => row[field]),
        frames * FIELDS.length,
      );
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

/** A session's recorder, as the page keeps one under the developer switch. */
export type Recorder = ReturnType<typeof create>;
