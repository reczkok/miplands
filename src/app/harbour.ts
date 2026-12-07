import { BODY, CELL, CROWN, type Cell } from './harbour-model.ts';
import { progress } from './harbour-progress.ts';
import './harbour.css';

const W = 136;
const H = 176;
// Topmost row reached by the bobbing crown
const TOP = 10;
const LANTERN = [68, 55] as const;

const SWEEP = 320;
const LIFTING = 38;
const LANDING = 154;

// Weight each group by newly covered silhouette pixels
const covered = new Set<number>();
const OUTLINE = BODY.map((cells) => {
  const before = covered.size;
  for (const [x, y] of cells) for (let dy = 0; dy < CELL.h; dy++) for (let dx = 0; dx < CELL.w; dx++) covered.add((y + dy) * W + x + dx);
  return covered.size - before;
});

interface Group {
  cells: readonly Cell[];
  crown: boolean;
  born: number;
  end?: number;
}

export interface Harbour {
  ask(job: object): void;
  start(job: object): void;
  settle(job: object): void;
  // All startup compiles have been requested. Some may still be running
  asked(): void;
  compiled(): void;
  ready(): void;
  destroy(): void;
}

export function createHarbour(host: HTMLElement, assets: string, texel: () => number, expected?: number): Harbour {
  const node = <K extends keyof HTMLElementTagNameMap>(tag: K, name: string, parent: HTMLElement) => {
    const element = document.createElement(tag);
    element.className = `harbour-${name}`;
    parent.append(element);
    return element;
  };
  const images: HTMLImageElement[] = [];
  const art = (parent: HTMLElement, name: string, file: string) => {
    const image = node('img', name, parent);
    image.src = `${assets}${file}.png`;
    image.alt = '';
    images.push(image);
    return image;
  };
  host.classList.add('harbour-cover');
  host.setAttribute('role', 'status');
  host.ariaLabel = 'Loading world';

  const sun = node('div', 'sun', host);
  const west = art(host, 'cloud harbour-west', 'cloud-west');
  const east = art(host, 'cloud harbour-east', 'cloud-east');
  const box = node('div', 'stage', host);
  const rig = node('div', 'rig', box);
  art(rig, 'layer', 'shelf');
  const shade = art(rig, 'layer', 'shade');
  const tide = art(node('div', 'window', rig), 'tide', 'tide');

  const canvas = (name: string) => {
    const element = node('canvas', name, rig);
    [element.width, element.height] = [W, H];
    const context = element.getContext('2d')!;
    context.imageSmoothingEnabled = false;
    return context;
  };
  const ground = canvas('layer');
  const flight = canvas('flight harbour-layer');
  const crowned = canvas('crown harbour-layer');
  const spark = art(rig, 'spark', 'lit');

  const caption = node('div', 'caption', host);
  art(caption, 'text', 'label');
  const edge = node('div', 'edge', host);
  const own = new Set<Element>(host.children);

  const atlas = new Image();
  atlas.src = `${assets}blocks.png`;
  images.push(atlas);

  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  let reduce = motion.matches;
  const epoch = performance.now();
  const now = () => performance.now() - epoch;
  let painted = false;
  let dead = false;
  let readyAt: number | undefined;
  let frame = 0;

  let scale = 1;
  let [left, top, width, height] = [0, 0, 0, 0];

  const jobs = progress(OUTLINE, expected);
  let all = false;
  let done = false;
  const groups: Group[] = [];
  let crown: Group | undefined;

  // Land groups in model order regardless of which compile finishes first. Reserve the crown for completion
  const sync = (t: number) => {
    const { landed, lifted } = jobs.reach();
    for (let n = groups.length; n < lifted; n++) groups.push({ cells: BODY[n]!, crown: false, born: t });
    for (let n = 0; n < landed; n++) groups[n]!.end ??= t;
    if (!crown && all) crown = { cells: CROWN, crown: true, born: t };
    if (crown && crown.end === undefined && done) crown.end = t;
  };
  const changed = () => {
    if (dead || readyAt !== undefined) return;
    sync(now());
    queue();
  };

  const loops: Animation[] = [];
  const bobs: { animation: Animation; ys: readonly number[] }[] = [];
  const steps = (values: readonly string[], key: string): Keyframe[] =>
    values.map((value, n) => ({ [key]: value, offset: n / (values.length - 1), easing: 'steps(1, end)' }));
  const loop = (element: Element, key: string, values: readonly string[], duration: number) => {
    const animation = element.animate(steps(values, key), { duration, iterations: Infinity, fill: 'both' });
    loops.push(animation);
    return animation;
  };
  const shift = (x: number, y: number) => `translate(${x}px, ${y}px)`;
  const bob = (element: Element, ys: readonly number[], duration: number) =>
    bobs.push({
      animation: loop(
        element,
        'transform',
        ys.map((y) => shift(0, y)),
        duration,
      ),
      ys,
    });
  bob(rig, [0, -1, -1, 0, 1, 1, 0], 2480);
  bob(crowned.canvas, [0, -1, -1, -2, -2, -1, -1, 0, 0], 1120);
  bob(flight.canvas, [0, 0, -1, -1, 0], 860);
  loop(
    tide,
    'transform',
    [0, 1, 2, 3, 0].map((n) => `translateX(${-n * 25}%)`),
    1180,
  );
  loop(sun, 'opacity', ['.15', '.21', '.29', '.37', '.43', '.37', '.29', '.21', '.15'], 5100);
  for (const [cloud, way, duration] of [
    [west, 1, 10800],
    [east, -1, 14400],
  ] as const) {
    loop(
      cloud,
      'transform',
      [0, 2, 4, 6, 8, 10, 8, 6, 4, 2, 0].map((x) => shift(way * x, 0)),
      duration,
    );
  }

  const ambient = (ms: number, play: boolean) => {
    for (const animation of loops) {
      animation.pause();
      animation.currentTime = reduce ? 0 : ms;
      if (play && !reduce) animation.play();
    }
  };

  const sweeps: Animation[] = [];
  const point = (angle: number) => {
    const [ox, oy] = [left + LANTERN[0] * scale, top + LANTERN[1] * scale];
    const [dx, dy] = [Math.cos(angle), Math.sin(angle)];
    const along = Math.min(
      dx > 1e-6 ? (width - ox) / dx : dx < -1e-6 ? -ox / dx : Infinity,
      dy > 1e-6 ? (height - oy) / dy : dy < -1e-6 ? -oy / dy : Infinity,
    );
    return [ox + dx * along, oy + dy * along] as const;
  };
  const wedge = (from: number, to: number) => {
    const origin = [left + LANTERN[0] * scale, top + LANTERN[1] * scale] as const;
    const corners = (
      [
        [width, height],
        [0, height],
        [0, 0],
        [width, 0],
      ] as const
    ).map((corner) => {
      let angle = (Math.atan2(corner[1] - origin[1], corner[0] - origin[0]) + Math.PI * 2) % (Math.PI * 2);
      while (angle < from) angle += Math.PI * 2;
      return { corner, angle };
    });
    const points = [
      origin,
      point(from),
      ...corners
        .sort((a, b) => a.angle - b.angle)
        .filter(({ angle }) => angle > from && angle < to)
        .map(({ corner }) => corner),
      point(to),
      origin,
    ];
    return `polygon(${points.map(([x, y]) => `${Math.round(x)}px ${Math.round(y)}px`).join(',')})`;
  };
  const sweep = (at: number, play: boolean) => {
    for (const animation of sweeps) animation.cancel();
    sweeps.length = 0;
    const masks: string[] = [];
    const rays: string[] = [];
    const turn = Math.PI * 2;
    for (let n = 0; n <= 16; n++) {
      const u = n / 16;
      const from = turn * (0.002 + 0.997 * (u * u * (3 - 2 * u)));
      masks.push(wedge(from, turn));
      rays.push(wedge(from, Math.min(turn, from + 0.042 * Math.PI)));
    }
    for (const [element, list] of [
      [host, masks],
      [edge, rays],
    ] as const) {
      const animation = element.animate(steps(list, 'clipPath'), { duration: SWEEP, fill: 'both' });
      animation.pause();
      animation.currentTime = at;
      if (play) animation.play();
      sweeps.push(animation);
    }
    sweeps[0]!.onfinish = () => destroy();
  };

  const layout = () => {
    width = host.clientWidth;
    height = host.clientHeight;
    let [above, below] = [0, 0];
    for (const child of host.children) {
      if (own.has(child)) continue;
      const { top: from, bottom: to } = child.getBoundingClientRect();
      if (to <= from) continue;
      if (from + to < height) above = Math.max(above, to);
      else below = Math.max(below, height - from);
    }

    const dpr = devicePixelRatio;
    const t = texel();
    const label = 11 * t;
    const margin = 6 * t;
    const across = (width - 2 * margin) / W;
    const down = (height - above - below - 2 * margin - label - 3 * t) / (H - TOP);
    scale = Math.max(1, Math.floor(Math.min(across, down) * dpr)) / dpr;
    const snap = (x: number) => Math.round(x * dpr) / dpr;
    left = snap((width - W * scale) / 2);
    top = snap(above + (height - above - below - (H - TOP) * scale - label - 3 * t) / 2 - TOP * scale);
    Object.assign(box.style, { left: `${left}px`, top: `${top}px`, width: `${W * scale}px`, height: `${H * scale}px` });
    Object.assign(spark.style, { left: `${60 * scale}px`, top: `${50 * scale}px`, width: `${17 * scale}px`, height: `${11 * scale}px` });
    for (const { animation, ys } of bobs)
      (animation.effect as KeyframeEffect).setKeyframes(
        steps(
          ys.map((y) => shift(0, y * scale)),
          'transform',
        ),
      );
    caption.style.top = `${top + H * scale + 3 * t}px`;
    caption.style.height = `${label}px`;
    const cloud = Math.max(1, Math.round(scale * dpr * 0.75)) / dpr;
    west.style.width = `${124 * cloud}px`;
    east.style.width = `${104 * cloud}px`;
    if (readyAt !== undefined) sweep(Math.min(SWEEP, now() - readyAt), true);
  };

  const block = (context: CanvasRenderingContext2D, cell: Cell, dy: number, squash = 0) =>
    context.drawImage(atlas, cell[3] * 16, 0, CELL.w, CELL.h, cell[0], cell[1] + dy + squash, CELL.w, CELL.h - squash);

  const paint = (t: number) => {
    if (!painted || dead) return;
    for (const context of [ground, flight, crowned]) context.clearRect(0, 0, W, H);
    const all = crown ? [...groups, crown] : groups;
    const standing: { cell: Cell; depth: number; dy: number; squash: number; gap?: number; far?: boolean }[] = [];
    const air: { cell: Cell; up: number; crown: boolean }[] = [];
    const dust: Group[] = [];
    const heights = new Map<number, number[]>();
    for (const group of all) {
      if (group.end === undefined) continue;
      const age = Math.max(0, t - group.end);
      const land = reduce ? 0 : age < 20 ? -Math.round((1 - age / 20) * (group.crown ? 12 : 6)) : age < 48 ? 1 : age < 76 ? -1 : 0;
      for (const cell of group.cells) {
        standing.push({ cell, depth: cell[2], dy: land === 1 ? 0 : land, squash: land === 1 ? 1 : 0 });
        if (!heights.has(cell[4])) heights.set(cell[4], []);
        heights.get(cell[4])!.push(cell[5]);
      }
      if (!reduce && age >= 20 && age < 118) dust.push(group);
    }

    const shadows = new Map<
      string,
      { cell: Cell; depth: number; dy: number; squash: number; gap: number; far: boolean; distance: number }
    >();
    for (const group of all) {
      if (group.end !== undefined) continue;
      const lift = reduce ? 1 : Math.min(1, 0.35 + Math.max(0, t - group.born) / 32);
      const up = Math.round((group.crown ? 13 : 7) * lift);
      for (const cell of group.cells) {
        air.push({ cell, up, crown: group.crown });
        let support = cell[6];
        for (const level of heights.get(cell[4]) ?? []) if (level < cell[5] && level > support) support = level;
        if (support >= cell[5]) continue;
        const gap = cell[5] - support;
        const distance = up + (gap - 1) * CELL.rise;
        const key = `${cell[4]}/${support}`;
        if ((shadows.get(key)?.distance ?? Infinity) > distance)
          shadows.set(key, { cell, depth: cell[2] - 86 * gap + 1, dy: 0, squash: 0, gap, far: distance > 14, distance });
      }
    }

    standing.push(...shadows.values());
    standing.sort((a, b) => a.depth - b.depth);
    for (const item of standing) {
      if (item.gap === undefined) {
        block(ground, item.cell, item.dy, item.squash);
        continue;
      }
      const [cx, cy, r] = [item.cell[0] + CELL.w / 2, item.cell[1] + item.gap * CELL.rise + 2, item.far ? 4 : 3];
      ground.fillStyle = item.far ? '#655e6680' : '#514c5890';
      ground.fillRect(cx - r, cy, 2 * r, 1);
      ground.fillRect(cx - r + 2, cy - 1, 2 * r - 4, 3);
    }
    for (const { cell, up, crown } of air.sort((a, b) => a.cell[2] - b.cell[2])) block(crown ? crowned : flight, cell, -up);
    for (const group of dust.slice(-3)) {
      const cell = group.cells.at(-1)!;
      const f = Math.floor((t - group.end! - 20) / 22);
      const [x, y] = [cell[0] + 5, cell[1] + 6];
      ground.fillStyle = f < 2 ? '#eed2a4' : '#b9a18c';
      ground.fillRect(x - 3 - f, y - 1 - Math.min(2, f), 2, 1);
      if (f < 3) ground.fillRect(x + 3 + f, y - 2 - (f === 1 ? 1 : 0), 1, 1);
    }
    shade.style.opacity = String(Math.min(1, groups.filter((group) => group.end !== undefined).length / 100));
  };

  const queue = () => {
    if (frame || dead || !painted || readyAt !== undefined) return;
    frame = requestAnimationFrame(() => {
      frame = 0;
      const t = now();
      paint(t);
      const all = crown ? [...groups, crown] : groups;
      if (!reduce && all.some((group) => (group.end === undefined ? t - group.born < LIFTING : t - group.end < LANDING))) queue();
    });
  };

  const onMotion = () => {
    reduce = motion.matches;
    ambient(now(), readyAt === undefined);
    queue();
  };

  const sized = new ResizeObserver(layout);
  sized.observe(host);
  // Recovery messages and credits can change the space available after mount
  const added = new MutationObserver(() => {
    for (const child of host.children) if (!own.has(child)) sized.observe(child);
    layout();
  });
  added.observe(host, { childList: true });
  for (const child of host.children) if (!own.has(child)) sized.observe(child);

  layout();
  ambient(0, true);
  motion.addEventListener('change', onMotion);
  void Promise.all(images.map((image) => image.decode())).then(
    () => {
      if (dead) return;
      painted = true;
      if (readyAt === undefined) paint(now());
      else destroy();
    },
    () => {},
  );

  function destroy() {
    if (dead) return;
    dead = true;
    cancelAnimationFrame(frame);
    for (const animation of [...loops, ...sweeps]) animation.cancel();
    motion.removeEventListener('change', onMotion);
    sized.disconnect();
    added.disconnect();
    host.remove();
  }

  return {
    ask(job) {
      jobs.ask(job);
      changed();
    },
    start(job) {
      jobs.start(job);
      changed();
    },
    settle(job) {
      jobs.settle(job);
      changed();
    },
    asked() {
      all = true;
      jobs.asked();
      changed();
    },
    compiled() {
      all = done = true;
      jobs.compiled();
      changed();
    },
    ready() {
      if (dead || readyAt !== undefined) return;
      const t = now();
      readyAt = t;
      const seated = t - LANDING;
      for (let n = groups.length; n < BODY.length; n++) groups.push({ cells: BODY[n]!, crown: false, born: seated });
      for (const group of groups) group.end ??= seated;
      crown ??= { cells: CROWN, crown: true, born: seated };
      crown.end ??= seated;
      cancelAnimationFrame(frame);
      frame = 0;
      host.style.pointerEvents = 'none';
      host.setAttribute('aria-hidden', 'true');
      if (reduce || !painted) return destroy();
      ambient(t, false);
      paint(t);
      host.classList.add('ready');
      sweep(0, true);
    },
    destroy,
  };
}
