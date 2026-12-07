export type Mode = 'foot' | 'air' | 'swim' | 'glide' | 'fly';
/** Chest-deep water takes precedence over floor contact */
export type Class = 'deep' | 'floor' | 'free';
/** Substeps sample none, space or tap. The remaining inputs arrive between frames */
export type Input = 'none' | 'space' | 'tap' | 'fly' | 'wings' | 'shove' | 'freed';
export type Response =
  | 'none'
  | 'jump'
  | 'softEntry'
  | 'diveIn'
  | 'openWings'
  | 'closeWings'
  | 'course'
  | 'slide'
  | 'flightOn'
  | 'flightOff'
  | 'shove'
  | 'freed';
export type Told = 'landed' | 'tookOff' | 'enteredWater' | 'leftWater' | 'wingsOpened' | 'wingsClosed' | 'flightOn' | 'flightOff' | 'freed';

export const MODES = ['foot', 'air', 'swim', 'glide', 'fly'] as const satisfies readonly Mode[];
export const CLASSES = ['deep', 'floor', 'free'] as const satisfies readonly Class[];
export const INPUTS = ['none', 'space', 'tap', 'fly', 'wings', 'shove', 'freed'] as const satisfies readonly Input[];

/** falling means the downward speed exceeds the threshold for opening the wings */
export interface Key {
  readonly mode: Mode;
  readonly class: Class;
  readonly input: Input;
  readonly falling: boolean;
}

export interface Row {
  /** Row ID in the design table */
  readonly name: string;
  readonly modes: readonly Mode[];
  readonly classes: readonly Class[];
  readonly inputs: readonly Input[];
  readonly falling?: boolean;
  readonly next: Mode;
  readonly response: Response;
  readonly told?: Told;
}

const MOVED = ['none', 'space', 'tap'] as const;
const PRESSED = ['space', 'tap'] as const;
const LANDED = ['foot', 'air', 'swim', 'glide'] as const;

/** Every combination of mode, contact, input and falling matches exactly one row */
export const ROWS: readonly Row[] = [
  { name: 'X1', modes: LANDED, classes: CLASSES, inputs: ['fly'], next: 'fly', response: 'flightOn', told: 'flightOn' },
  { name: 'Y1 deep', modes: ['fly'], classes: ['deep'], inputs: ['fly'], next: 'swim', response: 'flightOff', told: 'flightOff' },
  { name: 'Y1 floor', modes: ['fly'], classes: ['floor'], inputs: ['fly'], next: 'foot', response: 'flightOff', told: 'flightOff' },
  { name: 'Y1 free', modes: ['fly'], classes: ['free'], inputs: ['fly'], next: 'air', response: 'flightOff', told: 'flightOff' },

  { name: 'X2', modes: MODES, classes: CLASSES, inputs: ['wings'], next: 'glide', response: 'course', told: 'wingsOpened' },
  { name: 'X3 foot', modes: ['foot'], classes: CLASSES, inputs: ['shove'], next: 'air', response: 'shove', told: 'tookOff' },
  { name: 'X3 air', modes: ['air'], classes: CLASSES, inputs: ['shove'], next: 'air', response: 'shove' },
  { name: 'X3 swim', modes: ['swim'], classes: CLASSES, inputs: ['shove'], next: 'swim', response: 'shove' },
  { name: "X3' glide", modes: ['glide'], classes: CLASSES, inputs: ['shove'], next: 'glide', response: 'none' },
  { name: "X3' fly", modes: ['fly'], classes: CLASSES, inputs: ['shove'], next: 'fly', response: 'none' },

  { name: 'X4 deep', modes: LANDED, classes: ['deep'], inputs: ['freed'], next: 'swim', response: 'freed', told: 'freed' },
  { name: 'X4 floor', modes: LANDED, classes: ['floor'], inputs: ['freed'], next: 'foot', response: 'freed', told: 'freed' },
  { name: 'X4 free', modes: LANDED, classes: ['free'], inputs: ['freed'], next: 'air', response: 'freed', told: 'freed' },
  { name: 'X4 fly', modes: ['fly'], classes: CLASSES, inputs: ['freed'], next: 'fly', response: 'freed', told: 'freed' },

  { name: 'F5', modes: ['foot'], classes: ['deep'], inputs: MOVED, next: 'swim', response: 'softEntry', told: 'enteredWater' },
  { name: 'F1', modes: ['foot'], classes: ['floor'], inputs: PRESSED, next: 'air', response: 'jump', told: 'tookOff' },
  { name: 'F3', modes: ['foot'], classes: ['floor'], inputs: ['none'], next: 'foot', response: 'none' },
  { name: 'F4', modes: ['foot'], classes: ['free'], inputs: MOVED, next: 'air', response: 'none', told: 'tookOff' },

  { name: 'A3', modes: ['air'], classes: ['deep'], inputs: MOVED, next: 'swim', response: 'softEntry', told: 'enteredWater' },
  { name: 'A1', modes: ['air'], classes: ['floor'], inputs: MOVED, next: 'foot', response: 'none', told: 'landed' },
  {
    name: 'A4',
    modes: ['air'],
    classes: ['free'],
    inputs: ['tap'],
    falling: true,
    next: 'glide',
    response: 'openWings',
    told: 'wingsOpened',
  },
  { name: 'A6 tap', modes: ['air'], classes: ['free'], inputs: ['tap'], falling: false, next: 'air', response: 'none' },
  { name: 'A6', modes: ['air'], classes: ['free'], inputs: ['none', 'space'], next: 'air', response: 'none' },

  { name: 'S1', modes: ['swim'], classes: ['deep'], inputs: MOVED, next: 'swim', response: 'none' },
  { name: 'S3 jump', modes: ['swim'], classes: ['floor'], inputs: PRESSED, next: 'air', response: 'jump', told: 'leftWater' },
  { name: 'S3', modes: ['swim'], classes: ['floor'], inputs: ['none'], next: 'foot', response: 'none', told: 'leftWater' },
  { name: 'S4', modes: ['swim'], classes: ['free'], inputs: MOVED, next: 'air', response: 'none', told: 'leftWater' },

  { name: 'G4', modes: ['glide'], classes: ['deep'], inputs: MOVED, next: 'swim', response: 'diveIn', told: 'enteredWater' },
  { name: 'G2', modes: ['glide'], classes: ['floor'], inputs: MOVED, next: 'foot', response: 'slide', told: 'landed' },
  { name: 'G1', modes: ['glide'], classes: ['free'], inputs: ['tap'], next: 'air', response: 'closeWings', told: 'wingsClosed' },
  { name: 'G6', modes: ['glide'], classes: ['free'], inputs: ['none', 'space'], next: 'glide', response: 'none' },

  { name: 'Y2', modes: ['fly'], classes: CLASSES, inputs: MOVED, next: 'fly', response: 'none' },
];

export const matches = (row: Row, key: Key) =>
  row.modes.includes(key.mode) &&
  row.classes.includes(key.class) &&
  row.inputs.includes(key.input) &&
  (row.falling === undefined || row.falling === key.falling);

const indexOf = (key: Key) => {
  const mode = MODES.indexOf(key.mode);
  const contact = CLASSES.indexOf(key.class);
  const input = INPUTS.indexOf(key.input);
  return ((mode * CLASSES.length + contact) * INPUTS.length + input) * 2 + Number(key.falling);
};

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

export const transition = (key: Key): Row => TABLE[indexOf(key)]!;
