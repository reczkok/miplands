import type { Frame } from '@typegpu/kit';
import type { Tick } from '../tools/brushes.ts';
import type { Aim, Command, Scene } from './scene.ts';

// Keep world actions from startup so replay can reconstruct edits made before recording.
// Only record camera frames while recording is active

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

const LONGEST = 600;
const ROOM = LONGEST * 240;

export type Toggle =
  | 'skip'
  | 'toggleFlying'
  | 'toggleUpscale'
  | 'toggleSmooth'
  | 'toggleLevels'
  | 'freezeWater'
  | 'freezeHour'
  | 'toggleBrushes';
export type Act = 'select' | Toggle;

// Legacy recordings store verbs with an aim instead of resolved commands
export type Aimed = 'dig' | 'place' | 'throwCharge' | 'setCharge' | 'throwBig' | 'spring' | 'brush' | 'lift' | 'undo' | 'redo';

export interface Stance {
  time: number;
  recorded: boolean;
  selected: number;
  player: { position: number[]; yaw: number; pitch: number; flying: boolean };
}

type Without<Keys extends string> = { [Key in Keys]?: never };

export type Done = Stance &
  (
    | ({ act: 'select'; kind: number } & Without<'brush' | 'aim'>)
    | ({ act: Toggle } & Without<'kind' | 'brush' | 'aim'>)
    | { act: Aimed; kind?: number; brush?: Tick; aim?: Aim }
  );

// Apply the recorded target on replay without aiming a second time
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
  acts: (Done | Given)[];
}

const round = (value: number) => Math.round(value * 1e4) / 1e4;

function fileName(stamp = new Date()) {
  const pad = (n: number) => String(n).padStart(2, '0');
  return `miplands-session-${stamp.getFullYear()}-${pad(stamp.getMonth() + 1)}-${pad(stamp.getDate())}-${pad(stamp.getHours())}${pad(stamp.getMinutes())}${pad(stamp.getSeconds())}.json`;
}

export function create(scene: Scene, page: { width: () => number; height: () => number; upscale: () => number }) {
  const done: (Done | Given)[] = [];
  let given = 0;
  let path: Float64Array | undefined;
  let frames = 0;
  let started: Start | undefined;

  const stance = ({ now, on }: { now: number; on: boolean }): Stance => {
    const { player } = scene;
    return {
      time: round(now),
      recorded: on,
      selected: scene.selected,
      player: { position: [...player.position], yaw: player.yaw, pitch: player.pitch, flying: player.flying },
    };
  };

  const rowOf = (frame: Frame): Record<Field, number> => {
    const { player, day } = scene;
    const [eyeX, eyeY, eyeZ] = player.eye;
    const [playerX, playerY, playerZ] = player.position;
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
      // Store the simulation interval after the CATCHUP cap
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
    on: false,
    acts: done as readonly (Done | Given)[],
    // Between recordings the host still advances the frame index for actions
    now: 0,

    select(kind: number) {
      done.push({ act: 'select', kind, ...stance(this) });
    },

    act(act: Toggle) {
      done.push({ act, ...stance(this) });
    },

    command(command: Command) {
      done.push({ ...command, id: ++given, outcome: 'accepted', ...stance(this) });
    },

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

    get seconds() {
      return started ? this.now - started.time : 0;
    },
  };
}

export type Recorder = ReturnType<typeof create>;
