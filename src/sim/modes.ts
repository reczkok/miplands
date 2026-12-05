/**
 * The body's mode machine: one mode drives the body, and one row of `ROWS` says what each mode
 * becomes from what the body touches and what happened to it.
 */

/** What drives the body: walking, falling, swimming, open wings or flight. */
export type Mode = 'foot' | 'air' | 'swim' | 'glide' | 'fly';
/**
 * What the body touches, measured: water standing over the feet more than chest deep, a floor
 * the last sweep met under the feet out of such water, or neither.
 */
export type Class = 'deep' | 'floor' | 'free';
/**
 * What happened since the body was last read: nothing, Space held or just pressed, flight
 * toggled, wings opened on a course by a view, a blast's shove, or the body lifted out of a solid
 * that came round it. A substep reads the first three; the others come as they happen, between
 * frames.
 */
export type Input = 'none' | 'space' | 'tap' | 'fly' | 'wings' | 'shove' | 'freed';
/** What a row does to the body as it moves to the next mode; the player carries each out. */
export type Response = 'none' | 'jump' | 'softEntry' | 'diveIn' | 'openWings' | 'closeWings' | 'course' | 'slide' | 'flightOn' | 'flightOff' | 'shove' | 'freed';
/** What a row tells of: the body's contact and mode changes, which effects, hints and the HUD read. */
export type Told = 'landed' | 'tookOff' | 'enteredWater' | 'leftWater' | 'wingsOpened' | 'wingsClosed' | 'flightOn' | 'flightOff' | 'freed';

export const MODES = ['foot', 'air', 'swim', 'glide', 'fly'] as const satisfies readonly Mode[];
export const CLASSES = ['deep', 'floor', 'free'] as const satisfies readonly Class[];
export const INPUTS = ['none', 'space', 'tap', 'fly', 'wings', 'shove', 'freed'] as const satisfies readonly Input[];

/** What a row is picked by. `falling` says the body falls faster than wings open at, which only a tap in the air reads. */
export interface Key {
  readonly mode: Mode;
  readonly class: Class;
  readonly input: Input;
  readonly falling: boolean;
}

export interface Row {
  /** The row's name in the design's table. */
  readonly name: string;
  readonly modes: readonly Mode[];
  readonly classes: readonly Class[];
  readonly inputs: readonly Input[];
  /** Matches only a body falling, or only one not falling, when given. */
  readonly falling?: boolean;
  readonly next: Mode;
  readonly response: Response;
  readonly told?: Told;
}

const MOVED = ['none', 'space', 'tap'] as const;
const PRESSED = ['space', 'tap'] as const;
const LANDED = ['foot', 'air', 'swim', 'glide'] as const;

/** The transition table: every key matches exactly one row, which `transition` finds. */
export const ROWS: readonly Row[] = [
  // Flight toggled
  { name: 'X1', modes: LANDED, classes: CLASSES, inputs: ['fly'], next: 'fly', response: 'flightOn', told: 'flightOn' },
  { name: 'Y1 deep', modes: ['fly'], classes: ['deep'], inputs: ['fly'], next: 'swim', response: 'flightOff', told: 'flightOff' },
  { name: 'Y1 floor', modes: ['fly'], classes: ['floor'], inputs: ['fly'], next: 'foot', response: 'flightOff', told: 'flightOff' },
  { name: 'Y1 free', modes: ['fly'], classes: ['free'], inputs: ['fly'], next: 'air', response: 'flightOff', told: 'flightOff' },
  // A view opens the wings on a course
  { name: 'X2', modes: MODES, classes: CLASSES, inputs: ['wings'], next: 'glide', response: 'course', told: 'wingsOpened' },
  // A blast's shove throws a body off its floor; wings and flight never read it
  { name: 'X3 foot', modes: ['foot'], classes: CLASSES, inputs: ['shove'], next: 'air', response: 'shove', told: 'tookOff' },
  { name: 'X3 air', modes: ['air'], classes: CLASSES, inputs: ['shove'], next: 'air', response: 'shove' },
  { name: 'X3 swim', modes: ['swim'], classes: CLASSES, inputs: ['shove'], next: 'swim', response: 'shove' },
  { name: "X3' glide", modes: ['glide'], classes: CLASSES, inputs: ['shove'], next: 'glide', response: 'none' },
  { name: "X3' fly", modes: ['fly'], classes: CLASSES, inputs: ['shove'], next: 'fly', response: 'none' },
  // Lifted out of a solid that came round it, the body takes the mode what it now touches calls for; flight stays flight
  { name: 'X4 deep', modes: LANDED, classes: ['deep'], inputs: ['freed'], next: 'swim', response: 'freed', told: 'freed' },
  { name: 'X4 floor', modes: LANDED, classes: ['floor'], inputs: ['freed'], next: 'foot', response: 'freed', told: 'freed' },
  { name: 'X4 free', modes: LANDED, classes: ['free'], inputs: ['freed'], next: 'air', response: 'freed', told: 'freed' },
  { name: 'X4 fly', modes: ['fly'], classes: CLASSES, inputs: ['freed'], next: 'fly', response: 'freed', told: 'freed' },
  // On foot
  { name: 'F5', modes: ['foot'], classes: ['deep'], inputs: MOVED, next: 'swim', response: 'softEntry', told: 'enteredWater' },
  { name: 'F1', modes: ['foot'], classes: ['floor'], inputs: PRESSED, next: 'air', response: 'jump', told: 'tookOff' },
  { name: 'F3', modes: ['foot'], classes: ['floor'], inputs: ['none'], next: 'foot', response: 'none' },
  { name: 'F4', modes: ['foot'], classes: ['free'], inputs: MOVED, next: 'air', response: 'none', told: 'tookOff' },
  // In the air
  { name: 'A3', modes: ['air'], classes: ['deep'], inputs: MOVED, next: 'swim', response: 'softEntry', told: 'enteredWater' },
  { name: 'A1', modes: ['air'], classes: ['floor'], inputs: MOVED, next: 'foot', response: 'none', told: 'landed' },
  { name: 'A4', modes: ['air'], classes: ['free'], inputs: ['tap'], falling: true, next: 'glide', response: 'openWings', told: 'wingsOpened' },
  { name: 'A6 tap', modes: ['air'], classes: ['free'], inputs: ['tap'], falling: false, next: 'air', response: 'none' },
  { name: 'A6', modes: ['air'], classes: ['free'], inputs: ['none', 'space'], next: 'air', response: 'none' },
  // In the water
  { name: 'S1', modes: ['swim'], classes: ['deep'], inputs: MOVED, next: 'swim', response: 'none' },
  { name: 'S3 jump', modes: ['swim'], classes: ['floor'], inputs: PRESSED, next: 'air', response: 'jump', told: 'leftWater' },
  { name: 'S3', modes: ['swim'], classes: ['floor'], inputs: ['none'], next: 'foot', response: 'none', told: 'leftWater' },
  { name: 'S4', modes: ['swim'], classes: ['free'], inputs: MOVED, next: 'air', response: 'none', told: 'leftWater' },
  // On open wings
  { name: 'G4', modes: ['glide'], classes: ['deep'], inputs: MOVED, next: 'swim', response: 'diveIn', told: 'enteredWater' },
  { name: 'G2', modes: ['glide'], classes: ['floor'], inputs: MOVED, next: 'foot', response: 'slide', told: 'landed' },
  { name: 'G1', modes: ['glide'], classes: ['free'], inputs: ['tap'], next: 'air', response: 'closeWings', told: 'wingsClosed' },
  { name: 'G6', modes: ['glide'], classes: ['free'], inputs: ['none', 'space'], next: 'glide', response: 'none' },
  // In flight, which passes water and floors
  { name: 'Y2', modes: ['fly'], classes: CLASSES, inputs: MOVED, next: 'fly', response: 'none' },
];

/** Whether a row matches a key. */
export const matches = (row: Row, key: Key) =>
  row.modes.includes(key.mode) && row.classes.includes(key.class) && row.inputs.includes(key.input) && (row.falling === undefined || row.falling === key.falling);

const indexOf = (key: Key) => ((MODES.indexOf(key.mode as never) * CLASSES.length + CLASSES.indexOf(key.class as never)) * INPUTS.length + INPUTS.indexOf(key.input as never)) * 2 + Number(key.falling);

/** Every key's row, found once. */
const TABLE: Row[] = [];
for (const mode of MODES) {
  for (const klass of CLASSES) {
    for (const input of INPUTS) {
      for (const falling of [false, true]) {
        const key = { mode, class: klass, input, falling };
        TABLE[indexOf(key)] = ROWS.find((row) => matches(row, key))!;
      }
    }
  }
}

/** The one row a key picks. */
export const transition = (key: Key): Row => TABLE[indexOf(key)]!;
