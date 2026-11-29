import { stripName } from './art.ts';
/**
 * The loading screen: a little plot to stack the bar's blocks on while the world loads, with the
 * stage the load is at in a few words. Once the world is ready the stages close, a block still
 * landing lands, and the plot grows into the first frame, which then has the page to itself. It
 * is the page's script, small and reading only `public/blocks.png`, and fetches the world's after it.
 */
import { cell, credit } from './credit.ts';
import { draw, KINDS, lightOf, patterns, TALL, WIDE } from './cubes.ts';

/** The stages of a load, as the screen names them. */
const STAGES = { fetch: 'Fetching the world', trees: 'Growing trees', shaders: 'Building shaders', land: 'Raising the land' } as const;
export type Stage = keyof typeof STAGES;

/** The plot's columns a side, its soil and moss beneath what the player stacks, and how high a stack may grow. */
const SIDE = 4;
const BASE = 2;
const HIGHEST = 5;
/** A column's step across the picture and down it, and a block's height, in the cubes' texels. */
const ACROSS = WIDE / 2;
const DOWN = WIDE / 4;
const RISE = TALL - WIDE / 2;
/** A press held this long digs, by touch. */
const HOLD = 350;
/** Texels of room over the highest stack, for a block dropping in or chips flying, and at the sides, for dust. */
const ROOM = 2 * RISE + 4;
const MARGIN = 6;
/** The picture's top, room for flying chips and the highest stacks, which may pass behind the words above it. */
const OVERLAP = ROOM + 2 * RISE;
/** How much a tile's colours are pushed from grey, so the plot reads rich on the dark screen. */
const VIVID = 1.45;

/** A block the player stacked: its column, its height over the plot's base, and its kind. */
export interface Stacked {
  x: number;
  z: number;
  y: number;
  kind: number;
}

const touch = matchMedia('(pointer: coarse)').matches;
const screen = document.querySelector<HTMLElement>('#loading')!;
const plot = screen.querySelector<HTMLCanvasElement>('#plot')!;
const stage = screen.querySelector<HTMLElement>('#stage')!;
const marks = [...screen.querySelectorAll<HTMLElement>('#stages i')];
const bar = screen.querySelector<HTMLElement>('#stack-bar')!;
document.body.classList.toggle('touch', touch);
// Safari zooms on a double tap or a pinch whatever touch-action says, unless its gestures are refused
for (const kind of ['gesturestart', 'dblclick']) document.addEventListener(kind, (event) => event.preventDefault(), { passive: false });
// What the game is made with, in a corner while the world loads
screen.append(credit(() => cell() * 0.6));

/** The plot's columns, bottom up, and the kind chosen to stack. */
const columns = Array.from({ length: SIDE * SIDE }, () => [...Array<number>(BASE - 1).fill(KINDS[0]), KINDS[3]] as number[]);
let chosen: number = KINDS[0];
let aimed = -1;
let entered: ((stacked: Stacked[], kind: number) => void) | undefined;

/** The picture's corner for the plot's back column at its foot, and the picture's size: the plot's whole bounds, its highest stacks and front tip counted. */
const origin = [MARGIN + (SIDE - 1) * ACROSS, ROOM + (HIGHEST + BASE - 1) * RISE] as const;
const [width, height] = [SIDE * 2 * ACROSS + MARGIN * 2, origin[1] + (SIDE - 1) * 2 * DOWN + TALL + 2];
plot.width = width;
plot.height = height;
const context = plot.getContext('2d')!;
/**
 * Sizes the plot to whole device pixels a texel, as large as fits beside the words and the bar in
 * any window, tall, wide or a phone on its side, and never over 60% of the height.
 */
const fit = () => {
  const ratio = devicePixelRatio;
  const style = getComputedStyle(screen);
  const others = [...screen.children].filter((child) => child !== plot && getComputedStyle(child).position !== 'absolute') as HTMLElement[];
  const taken = others.reduce((sum, child) => sum + child.offsetHeight + parseFloat(style.rowGap), 0);
  const room = innerHeight - parseFloat(style.paddingTop) - parseFloat(style.paddingBottom) - taken;
  const tall = Math.min(room, innerHeight * 0.6) / (height - OVERLAP);
  const scale = Math.max(1, Math.floor(Math.min(tall, (innerWidth * 0.86) / width) * ratio)) / ratio;
  plot.style.width = `${width * scale}px`;
  plot.style.height = `${height * scale}px`;
  plot.style.marginTop = `${-OVERLAP * scale}px`;
  plot.style.setProperty('--texel', `${scale}px`);
};
fit();
addEventListener('resize', fit);
// The words and the bar settle as the font loads and the stages change: the plot takes the room they leave
const settle = new ResizeObserver(() => fit());
for (const child of screen.children) if (child !== plot) settle.observe(child);
const at = (x: number, z: number, y: number) => [origin[0]! + (x - z) * ACROSS, origin[1]! + (x + z) * DOWN - y * RISE] as const;

const tiles = new Map<number, HTMLCanvasElement>();
const cubes = KINDS.map((kind) => {
  const cube = document.createElement('canvas');
  cube.className = 'cube';
  cube.addEventListener('pointerdown', (event) => {
    event.stopPropagation();
    choose(kind);
  });
  bar.append(cube);
  return cube;
});

function choose(kind: number) {
  chosen = kind;
  cubes.forEach((cube, n) => cube.classList.toggle('chosen', KINDS[n] === kind));
}

/** A block dropping onto its column, chips and dust flying, and a sparkle on a top, each from when it began, in milliseconds. */
const drops = new Map<number, number>();
interface Mote {
  x: number;
  y: number;
  dx: number;
  dy: number;
  size: number;
  color: string;
  born: number;
  life: number;
  fall: number;
}
const motes: Mote[] = [];
let sparkle: { x: number; y: number; born: number } | undefined;
const DROP = 360;
/** How long the closed stages show before the plot grows into the world. */
const CLOSED = 320;
/** A dropping block's height over where it lands, in texels, and its squash, at `t` milliseconds in. */
const dropAt = (t: number): [lift: number, squash: number] =>
  t < 140 ? [Math.round(-2 * RISE * (1 - (t / 140) ** 2)), 0] : t < 220 ? [0, 1] : t < 300 ? [-2, 0] : t < DROP ? [-1, 0] : [0, 0];

function paint(now = performance.now()) {
  // A pointer can cross the plot before the patterns decode, and there is nothing to draw until then
  if (!tiles.size) return;
  context.clearRect(0, 0, width, height);
  // Back to front: the far corner first, each column bottom up
  for (let sum = 0; sum <= (SIDE - 1) * 2; sum++) {
    for (let x = 0; x < SIDE; x++) {
      const z = sum - x;
      if (z < 0 || z >= SIDE) continue;
      const column = columns[x * SIDE + z]!;
      const dropping = drops.get(x * SIDE + z);
      column.forEach((kind, y) => {
        const [left, top] = at(x, z, y);
        const [lift, squash] = dropping !== undefined && y === column.length - 1 ? dropAt(now - dropping) : [0, 0];
        // Squashed, a block lands a texel wider each side and two lower on top
        context.drawImage(tiles.get(kind)!, left - squash, top + lift + squash * 2, WIDE + squash * 2, TALL - squash * 2);
      });
      if (x * SIDE + z === aimed && !touch) {
        // Where the next block lands, outlined
        const [left, top] = at(x, z, column.length);
        context.strokeStyle = '#fff';
        context.lineWidth = 1;
        context.beginPath();
        context.moveTo(left + ACROSS, top + 0.5);
        context.lineTo(left + WIDE - 0.5, top + DOWN);
        context.lineTo(left + ACROSS, top + DOWN * 2 - 0.5);
        context.lineTo(left + 0.5, top + DOWN);
        context.closePath();
        context.stroke();
      }
    }
  }
  for (const mote of motes) {
    if (now < mote.born) continue;
    const t = (now - mote.born) / 1000;
    context.globalAlpha = Math.max(0, 1 - (now - mote.born) / mote.life);
    context.fillStyle = mote.color;
    context.fillRect(Math.round(mote.x + mote.dx * t), Math.round(mote.y + mote.dy * t + mote.fall * t * t), mote.size, mote.size);
  }
  context.globalAlpha = 1;
  if (sparkle) {
    // A glint in three frames: a dot, a cross, a dot
    const frame = Math.floor((now - sparkle.born) / 90);
    context.fillStyle = '#fff';
    context.fillRect(sparkle.x, sparkle.y, 1, 1);
    if (frame === 1) {
      context.fillRect(sparkle.x - 1, sparkle.y, 3, 1);
      context.fillRect(sparkle.x, sparkle.y - 1, 1, 3);
    }
  }
}

/** Paints frames while anything moves, and stops when all is still. */
let moving = false;
function animate() {
  if (moving) return;
  moving = true;
  const frame = (now: number) => {
    for (const [n, born] of drops) if (now - born >= DROP) drops.delete(n);
    for (let n = motes.length - 1; n >= 0; n--) if (now - motes[n]!.born >= motes[n]!.life) motes.splice(n, 1);
    if (sparkle && now - sparkle.born >= 270) sparkle = undefined;
    paint(now);
    if (drops.size || motes.length || sparkle) requestAnimationFrame(frame);
    else moving = false;
  };
  requestAnimationFrame(frame);
}
const spread = (low: number, high: number) => low + Math.random() * (high - low);
/** Pixel dust puffing out at a block's foot as it lands. */
function puff(n: number, y: number, born: number) {
  const [left, top] = at(Math.floor(n / SIDE), n % SIDE, y);
  for (let k = 0; k < 8; k++) {
    const side = k % 2 ? 1 : -1;
    motes.push({ x: left + ACROSS + side * spread(ACROSS - 2, ACROSS), y: top + TALL - DOWN - spread(0, 3), dx: side * spread(12, 30), dy: -spread(2, 10), size: 1, color: '#e9dfc8', born, life: spread(250, 400), fall: 30 });
  }
}
/** A dug block breaking into chips of its own colours, which fly up and fall away. */
function chip(n: number, y: number, kind: number) {
  const [left, top] = at(Math.floor(n / SIDE), n % SIDE, y);
  const pixels = tiles.get(kind)!.getContext('2d')!.getImageData(0, 0, WIDE, TALL).data;
  const now = performance.now();
  for (let k = 0; k < 9; k++) {
    let [px, py] = [0, 0];
    do [px, py] = [Math.floor(Math.random() * WIDE), Math.floor(Math.random() * TALL)];
    while (pixels[(py * WIDE + px) * 4 + 3] === 0);
    const at4 = (py * WIDE + px) * 4;
    motes.push({ x: left + px, y: top + py, dx: (px - ACROSS) * spread(2, 4), dy: -spread(25, 55), size: k % 3 ? 2 : 3, color: `rgb(${pixels[at4]},${pixels[at4 + 1]},${pixels[at4 + 2]})`, born: now, life: spread(450, 650), fall: 140 });
  }
  animate();
}
/** Now and then, a glint on one of the plot's tops. */
function glint() {
  if (!screen.isConnected) return;
  if (!moving && tiles.size) {
    const n = Math.floor(Math.random() * SIDE * SIDE);
    const [left, top] = at(Math.floor(n / SIDE), n % SIDE, columns[n]!.length - 1);
    sparkle = { x: left + Math.round(spread(5, WIDE - 5)), y: top + Math.round(spread(2, DOWN * 2 - 2)), born: performance.now() };
    animate();
  }
  setTimeout(glint, spread(1200, 2600));
}

/** The column under a point of the picture: the nearest whose top or sides cover it. */
function columnAt(px: number, py: number) {
  let found = -1;
  for (let sum = 0; sum <= (SIDE - 1) * 2; sum++) {
    for (let x = 0; x < SIDE; x++) {
      const z = sum - x;
      if (z < 0 || z >= SIDE) continue;
      const column = columns[x * SIDE + z]!;
      const [left, top] = at(x, z, column.length - 1);
      const [dx, dy] = [px - left - ACROSS, py - top - DOWN];
      const onTop = Math.abs(dx) / ACROSS + Math.abs(dy) / DOWN <= 1;
      const onSide = Math.abs(dx) <= ACROSS && dy >= 0 && dy <= column.length * RISE + DOWN - Math.abs(dx) / 2;
      if (onTop || onSide) found = x * SIDE + z;
    }
  }
  return found;
}

const pointAt = (event: PointerEvent) => {
  const box = plot.getBoundingClientRect();
  return columnAt(((event.clientX - box.left) / box.width) * width, ((event.clientY - box.top) / box.height) * height);
};
const stack = (n: number) => {
  const column = columns[n];
  if (!column || column.length >= HIGHEST + BASE) return;
  column.push(chosen);
  const now = performance.now();
  drops.set(n, now);
  puff(n, column.length - 1, now + 140);
  animate();
};
const dig = (n: number) => {
  const column = columns[n];
  if (!column || column.length <= BASE) return;
  chip(n, column.length - 1, column.pop()!);
};

let held: ReturnType<typeof setTimeout> | undefined;
let pressed = -1;
plot.addEventListener('pointerdown', (event) => {
  event.preventDefault();
  const n = pointAt(event);
  if (event.button === 2) return dig(n);
  if (event.pointerType !== 'touch') return stack(n);
  // By touch a tap stacks and a hold digs
  pressed = n;
  held = setTimeout(() => {
    dig(pressed);
    pressed = -1;
  }, HOLD);
});
plot.addEventListener('pointerup', () => {
  clearTimeout(held);
  if (pressed >= 0) stack(pressed);
  pressed = -1;
});
plot.addEventListener('pointermove', (event) => {
  const n = pointAt(event);
  if (n === aimed) return;
  aimed = n;
  if (!moving) paint();
});
plot.addEventListener('pointerleave', () => {
  aimed = -1;
  if (!moving) paint();
});
plot.addEventListener('contextmenu', (event) => event.preventDefault());
addEventListener('keydown', onKey);
addEventListener('wheel', onWheel, { passive: true });
function onKey(event: KeyboardEvent) {
  const digit = Number(event.key);
  if (digit >= 1 && digit <= KINDS.length) choose(KINDS[digit - 1]!);
}
function onWheel(event: WheelEvent) {
  const n = (KINDS.indexOf(chosen as (typeof KINDS)[number]) + Math.sign(event.deltaY) + KINDS.length) % KINDS.length;
  choose(KINDS[n]!);
}

function enter() {
  if (!entered) return;
  removeEventListener('keydown', onKey);
  removeEventListener('resize', fit);
  settle.disconnect();
  removeEventListener('wheel', onWheel);
  const stacked: Stacked[] = [];
  columns.forEach((column, n) => column.slice(BASE).forEach((kind, y) => stacked.push({ x: Math.floor(n / SIDE), z: n % SIDE, y, kind })));
  entered(stacked, chosen);
  entered = undefined;
  screen.classList.add('gone');
  document.body.classList.remove('loading');
  setTimeout(() => screen.remove(), 900);
}

void (async () => {
  const strip = await patterns(`${import.meta.env.BASE_URL}${stripName}`);
  const light = lightOf([0.45, 0.8, 0.4], 0);
  for (const [n, kind] of KINDS.entries()) {
    const tile = document.createElement('canvas');
    draw(tile, strip, kind, light);
    vivid(tile);
    tiles.set(kind, tile);
    draw(cubes[n]!, strip, kind, light);
    vivid(cubes[n]!);
  }
  choose(chosen);
  paint();
  screen.classList.add('drawn');
  setTimeout(glint, 900);
})();

/** Pushes a cube's colours from grey and deepens them a little, for the dark screen. */
function vivid(canvas: HTMLCanvasElement) {
  const context = canvas.getContext('2d')!;
  const image = context.getImageData(0, 0, canvas.width, canvas.height);
  const data = image.data;
  for (let at = 0; at < data.length; at += 4) {
    const grey = data[at]! * 0.2126 + data[at + 1]! * 0.7152 + data[at + 2]! * 0.0722;
    for (let c = 0; c < 3; c++) data[at + c] = 255 * ((grey + (data[at + c]! - grey) * VIVID) / 255) ** 1.22;
  }
  context.putImageData(image, 0, 0);
}

/** The screen's side of the load, which the page tells how far it has come and asks to go in. */
export const loading = {
  /** Shows a stage of the load, and how far it has come, from 0 to 1 when known. */
  stage(now: Stage, share?: number) {
    const index = Object.keys(STAGES).indexOf(now);
    stage.textContent = STAGES[now];
    marks.forEach((mark, n) => {
      mark.classList.toggle('done', n < index);
      mark.classList.toggle('now', n === index);
      mark.style.setProperty('--share', String(n === index ? (share ?? 0) : n < index ? 1 : 0));
    });
  },
  /**
   * Goes in once the world is ready, calling `enter` with what was stacked and the chosen kind: the
   * stages close at once, and the plot grows into the world when a landing block has landed.
   */
  ready(going: (stacked: Stacked[], kind: number) => void) {
    entered = going;
    screen.classList.add('ready');
    stage.textContent = 'Ready';
    const landed = Math.max(0, ...[...drops.values()].map((born) => born + DROP - performance.now()));
    setTimeout(enter, Math.max(landed, CLOSED));
  },
  /** Goes in at once, as a profile or a recording asks. */
  skip() {
    enter();
  },
};
loading.stage('fetch');
void import('./index.ts');
