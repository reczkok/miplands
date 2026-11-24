import { instances, lines, materials, meshPool, type Lines } from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { d, std, type TgpuRoot } from 'typegpu';
import { Mode, type Blocks, type Shape } from './blocks.ts';
import { Kind, SEA, woody } from './cells.ts';
import type { Effects } from './effects.ts';
import { facing, HEIGHT, RADIUS, type Player } from './player.ts';
import * as risingOf from './rising.ts';
import type { Terrain } from './terrain.ts';

/**
 * The sandbox: one stone monument near the spawn, the home landmark, and pillars the player sets
 * wherever they aim, as many as they like. Two stones link when they stand in range and in sight of
 * each other, and a glider that comes near a link is carried along it.
 */

/** The monument's footprint: a 9 by 9 core in an 11 by 11 box whose ring carries a stair. */
const CORE = 9;
const BOX = 11;
/** How tall the monument stands over the highest ground under it. */
const TALL = 70;
/** Where the monument stands: on the best footing this many cells from the spawn. */
const NEAR = [40, 120] as const;
/** How far apart two stones may stand and link. */
const RANGE = 260;
/**
 * A pillar: a plinth 3 by 3 cells and `BASE` high, a shaft a cell across up to `STONE` and a lamp on
 * top; its light hangs `PILLAR_EYE` over its foot.
 */
const BASE = 2;
const STONE = 14;
const PILLAR_EYE = 16;
/** The most pillars standing at once. */
const PILLARS = 512;
/** The monument's light hangs this far over its top. */
const BEACON = 5;
/** Ribbons for the links, the ghost and the preview's rings, the points along each, and the dashed lines, runs and beads drawn at once. */
const RIBBONS = 2048;
const BENDS = 6;
const DASHES = 48;
const GLOWS = 32;
const BALLS = 64;
/** A link's field: within `radius` cells of it a glider or a flyer is pushed along it, hardest on the line. */
const FIELD = { radius: 25 };
/**
 * A ribbon's width near the eye, in cells, and the points a cell spans one cell from the eye in a
 * window about 900 points tall, to turn it into points.
 */
const WORLD = 0.35;
const SPREAD = 780;
/** A new link grows out over `GROW` seconds, the next `STAGGER` after it, `RISE` after the pillar stands. */
const GROW = 0.3;
const STAGGER = 0.1;
const RISE = 0.08;
/**
 * Where a pillar is set: on the land the view meets within `AIM` cells, its footprint's ground
 * climbing at most `UNEVEN` cells across and `CLEAR` cells clear of other stones; its ghost `GHOSTS`
 * lines at most, its edges `EDGE` points wide and its cells' `CELL`.
 */
const AIM = 80;
const UNEVEN = 1;
const CLEAR = 4;
const GHOSTS = 40;
const EDGE = 4.5;
const CELL = 2;
/** How far off a pillar can be taken back from. */
const TAKES = 40;
/**
 * How far the land may stand over a line between two stones and still let them see each other: the
 * land far from the player comes from coarser maps, and a grazing line should not come and go with them.
 */
const GRAZE = 2;

const WARM = [1, 0.72, 0.36] as const;
const STARRY = [1, 0.9, 0.65] as const;
const WHITE = [1, 0.9, 0.7] as const;
/** A link's light, and a link just grown. */
const JOINED = [1.4, 0.85, 0.32] as const;
const FRESH = [2.6, 2.2, 1.6] as const;
/** A field felt: the link's glow around the body, hot at its middle, and the streaks running along it. */
const TRAIL = [1.5, 0.9, 0.3] as const;
const HOT = [3.2, 2.6, 1.6] as const;
const STREAK = [2, 1.7, 1.15] as const;
/**
 * The ghost at the aim and the links it would make: gold where it would link, amber where it may
 * stand but would link to nothing, red where it may not stand.
 */
const GHOST = [2.6, 1.85, 0.9] as const;
const UNLIT = [3, 1.1, 0.15] as const;
const UNFIT = [2.2, 0.45, 0.2] as const;
const JOINS = [3.2, 2.2, 0.9] as const;
/**
 * A preview link: a dashed ribbon `least` points wide at the narrowest, as wide as a link up close,
 * its rim `rim` dark so it holds against sunlit grass; and the ring on the stone it would join,
 * `ring` of its distance across in `segments`.
 */
const PREVIEW = { least: 5, rim: 0.3, ring: 0.035, segments: 16 } as const;
/** How dark a link's or a ghost's rim is against its core. */
const RIM = 0.06;
/** How far towards the eye the field's light is drawn, as a share of its distance, so it lies on top of the link. */
const PULL = 0.003;

/**
 * A link: an opaque ribbon, drawn into depth so the sky drawn after it cannot cover it, with a core
 * of its colour and a rim darkened to `color.w` of it, so the rim shows against bright sky and the
 * core against dark land.
 */
const banded = (fragment: lines.Fragment) => {
  'use gpu';
  const rim = std.smoothstep(0.3, 0.65, std.abs(fragment.across));
  const color = fragment.color.xyz * std.mix(1, fragment.color.w, rim);
  return d.vec4f(color * fragment.coverage, fragment.coverage);
};
/** A dashed line, banded as a link, four cells on and three off. */
const dashing = (fragment: lines.Fragment) => {
  'use gpu';
  const rim = std.smoothstep(0.3, 0.65, std.abs(fragment.across));
  const alpha = fragment.coverage * lines.dash(fragment, 4, 3);
  return d.vec4f(fragment.color.xyz * std.mix(1, fragment.color.w, rim) * alpha, alpha);
};
/** Light running over a link, added onto it, brightest along its middle with a soft edge. */
const glowing = (fragment: lines.Fragment) => {
  'use gpu';
  const core = 1 - fragment.across * fragment.across;
  const alpha = fragment.coverage * (0.3 + 0.7 * core * core);
  return d.vec4f(fragment.color.xyz * alpha, alpha);
};

const Light = instances.define('PillarLight', {
  host: { glow: d.f32, tint: d.vec3f },
  material: (_point, light) => {
    'use gpu';
    return materials.glow(light.tint, light.glow);
  },
});

type V3 = [number, number, number];

/** The monument: the column at the middle of its core, and the height of its top surface. */
export interface Home {
  x: number;
  z: number;
  top: number;
}

/** A stone that links: the monument, or a pillar with the cells it filled. */
interface Node {
  /** Where its light hangs, which its links run between. */
  at: V3;
  cells?: V3[];
  /** A pillar's foot cell, under the middle of it. */
  foot?: V3;
  /** How bright it flares over its glow, falling back to none. */
  flare: number;
}

interface Link {
  a: Node;
  b: Node;
  length: number;
  /** When it began to grow, -Infinity for one that stood at once, and whether it has reached `b`. */
  born: number;
  arrived: boolean;
}

export interface Needs {
  blocks: Blocks;
  player: Player;
  effects: Effects;
  terrain: Pick<Terrain, 'heightAt' | 'landAt'>;
  /** Puts a kind into a cell as the game does, so a lamp lights. */
  put: (x: number, y: number, z: number, kind: number) => void;
  spawn: readonly number[];
  /** Whether standing water covers a column. */
  wet: (x: number, z: number) => boolean;
  /** Rolls dust out over the ground at the foot of what stands up, as `rising` asks. */
  dust: (at: readonly number[], radius: number, kind: number, count: number) => void;
}

/** The links a pillar set at the aim would make, drawn from where its light would stand, and why it would make none. */
interface Preview {
  key: string;
  foot: V3;
  from: V3;
  joins: V3[];
  why: string;
}

/** Where the view would set a pillar: its middle column, the ground under each cell of its footprint, and whether it may stand there, or why not. */
interface Site {
  x: number;
  z: number;
  y: number;
  grounds: number[];
  ok: boolean;
  why: string;
}

/** Creates the sandbox: its monument stands once the land round the spawn is known. */
export function create(root: TgpuRoot, { blocks, player, effects, terrain, put, spawn, wet, dust }: Needs) {
  const pool = meshPool.create(root, meshPool.roomFor([meshes.icosphere({ radius: 1, segments: 1 })]));
  const ball = pool.add(meshes.icosphere({ radius: 1, segments: 1 }));
  const set = instances.create(root, pool, { kind: Light, capacity: 1 + PILLARS + BALLS });
  const lights = Array.from({ length: 1 + PILLARS }, () => set.add(ball, { scale: 0 }));
  const balls = Array.from({ length: BALLS }, () => set.add(ball, { scale: 0 }));
  const ribbons = lines.create(root, { capacity: RIBBONS, length: BENDS, units: 'points', blend: 'opaque', shade: banded, label: 'pillar links' });
  const glows = lines.create(root, { capacity: GLOWS, length: BENDS, units: 'points', blend: 'add', shade: glowing, label: 'pillar field' });
  const dashes = lines.create(root, { capacity: DASHES, length: BENDS, units: 'points', blend: 'opaque', shade: dashing, startCap: lines.caps.butt, endCap: lines.caps.butt, label: 'pillar reach' });
  const outlines = lines.create(root, { capacity: GHOSTS, length: 2, units: 'points', blend: 'opaque', shade: banded, label: 'pillar ghost' });
  const rising = risingOf.create(root, { blocks, dust, ground: (x, z) => Math.round(landOf(x, z)) });
  const positions = new Float32Array(BENDS * 3);
  const widths = new Float32Array(BENDS);
  const tint = new Float32Array(4);
  const tints = new Float32Array(BENDS * 4);

  /** The land's height at a column: the volume's ground where it holds the column, else the levels'. */
  const landOf = (x: number, z: number) => {
    const [cx, cz] = [Math.floor(x), Math.floor(z)];
    return (blocks.holds(cx, cz) ? blocks.ground(cx, cz) : terrain.heightAt(x, z)) ?? 0;
  };
  /** The bare land's height at a column, under any tree standing there where the volume holds it. */
  const soilOf = (x: number, z: number) => {
    let y = blocks.ground(x, z);
    while (y > 0 && woody(blocks.get(x, y - 1, z))) y--;
    return y;
  };

  let home: Home | undefined;
  const nodes: Node[] = [];
  let links: Link[] = [];
  /** Where the aim would set a pillar, and the ghost drawn last, by what it showed. */
  let aimSite: Site | undefined;
  let outlined = '';
  /** The links a pillar set at the aim would make, kept until the aim moves to another cell or the stones change. */
  let preview: Preview | undefined;
  let changes = 0;
  /** Whether a pillar is standing up now. */
  let standing = false;
  /** The pillar E would take back now, if any. */
  let aimed: Node | undefined;
  /** Whether E is held to place a pillar, showing its ghost at the aim until let go. */
  let placing = false;
  /** The link whose field the body is in: the way it pushes, 1 towards `b`, how hard, how far along it, and when it was felt. */
  let field: { a: Node; b: Node; way: number; strength: number; along: number } | undefined;
  let felt = -Infinity;
  let time = 0;
  /** The monument's stamp, waiting to be laid with the player held on its top. */
  let raising: { top: V3; laid: boolean } | undefined;
  /** The keys used once, after which their prompts no longer show. */
  const used = { place: false, take: false };

  const pillars = () => nodes.filter((node) => node.cells);
  const apart = (a: readonly number[], b: readonly number[]) => Math.hypot(b[0]! - a[0]!, b[1]! - a[1]!, b[2]! - a[2]!);
  const toward = (a: readonly number[], b: readonly number[], t: number): V3 => [a[0]! + (b[0]! - a[0]!) * t, a[1]! + (b[1]! - a[1]!) * t, a[2]! + (b[2]! - a[2]!) * t];
  const unit = (v: readonly number[]) => {
    const length = Math.hypot(v[0]!, v[1]!, v[2]!) || 1;
    return v.map((x) => x / length) as V3;
  };
  const dot = (a: readonly number[], b: readonly number[]) => a[0]! * b[0]! + a[1]! * b[1]! + a[2]! * b[2]!;
  const minus = (a: readonly number[], b: readonly number[]): V3 => [a[0]! - b[0]!, a[1]! - b[1]!, a[2]! - b[2]!];
  const mix = (a: readonly number[], b: readonly number[], t: number) => a.map((v, n) => v + (b[n]! - v) * t);
  const ease = (t: number) => 1 - (1 - t) ** 3;

  /** Whether the player's body, standing, overlaps a solid cell. */
  const buried = () => {
    const [px, py, pz] = player.position;
    for (let x = Math.floor(px - RADIUS); x <= Math.floor(px + RADIUS); x++)
      for (let y = Math.floor(py); y <= Math.floor(py + HEIGHT - 1e-5); y++)
        for (let z = Math.floor(pz - RADIUS); z <= Math.floor(pz + RADIUS); z++) if (blocks.holds(x, z) && blocks.solid(x, y, z)) return true;
    return false;
  };
  /** Lifts a body that stone was laid around onto the first clear cell above it, standing on what was laid. */
  function unbury() {
    for (let n = 0; n < 256 && buried(); n++) player.position[1] = Math.floor(player.position[1]) + 1;
  }

  /** Raises the monument on the best footing `NEAR` cells from the spawn, once the volume holds it, with the player on its top. */
  function site() {
    const [sx, sz] = [Math.floor(spawn[0]!), Math.floor(spawn[2]!)];
    if (!blocks.ready || terrain.landAt(sx, sz) === undefined) return;
    const half = (BOX - 1) / 2;
    let best = { x: sx, z: sz, low: -Infinity };
    for (let dz = -NEAR[1]; dz <= NEAR[1]; dz += 4) {
      for (let dx = -NEAR[1]; dx <= NEAR[1]; dx += 4) {
        const out = Math.hypot(dx, dz);
        if (out < NEAR[0] || out > NEAR[1]) continue;
        let low = Infinity;
        for (let z = -4; z <= 4 && low > best.low; z++) for (let x = -4; x <= 4; x++) low = Math.min(low, terrain.landAt(sx + dx + x, sz + dz + z) ?? -Infinity);
        if (low > best.low) best = { x: sx + dx, z: sz + dz, low };
      }
    }
    if (best.low === -Infinity) return;
    const ring = (lx: number, lz: number) => terrain.landAt(best.x + lx - half, best.z + lz - half) ?? best.low;
    const inset = (BOX - CORE) / 2;
    let [high, low] = [-Infinity, Infinity];
    for (let lz = 0; lz < BOX; lz++) {
      for (let lx = 0; lx < BOX; lx++) {
        const h = ring(lx, lz);
        low = Math.min(low, h);
        if (lx >= inset && lx < BOX - inset && lz >= inset && lz < BOX - inset) high = Math.max(high, h);
      }
    }
    home = { x: best.x, z: best.z, top: high + TALL };
    const node: Node = { at: [home.x + 0.5, home.top + BEACON, home.z + 0.5], flare: 1 };
    nodes.push(node);
    raising = { top: [home.x + 0.5, home.top, home.z + 0.5], laid: false };
    blocks.stamp([shapeOf(home.x, home.z, low - 6, home.top, ring)], () => {
      raising!.laid = true;
      link(node, time + RISE);
      effects.burst(node.at, { count: 600, scatter: 50, color: [7, 4.5, 1.8, 1], size: 1, life: 2.6 });
    });
  }

  /** Where the view meets the land or a block within `AIM` cells. */
  function aimedCell(): V3 | undefined {
    const eye = player.eye;
    const ray = facing(player.yaw, player.pitch);
    for (let t = 0.5; t <= AIM; t += 0.25) {
      const [x, y, z] = [eye[0] + ray[0] * t, eye[1] + ray[1] * t, eye[2] + ray[2] * t];
      const [cx, cy, cz] = [Math.floor(x), Math.floor(y), Math.floor(z)];
      if (blocks.holds(cx, cz) ? blocks.solid(cx, cy, cz) : y <= landOf(x, z)) return [cx, cy, cz];
    }
    return undefined;
  }

  /** Where the view would set a pillar, and whether it may stand there, or why not; none where the view meets no land. */
  function siteFor(): Site | undefined {
    const hit = aimedCell();
    if (!hit) return undefined;
    const [x, , z] = hit;
    const grounds: number[] = [];
    let [far, soaked, wooded] = [false, false, false];
    for (let dz = -1; dz <= 1; dz++) {
      for (let dx = -1; dx <= 1; dx++) {
        const [cx, cz] = [x + dx, z + dz];
        if (!blocks.holds(cx, cz)) {
          far = true;
          grounds.push(Math.round(landOf(cx, cz)));
          continue;
        }
        const soil = soilOf(cx, cz);
        if (blocks.ground(cx, cz) !== soil) wooded = true;
        if (soil <= SEA || wet(cx, cz)) soaked = true;
        grounds.push(soil);
      }
    }
    const y = grounds[4]!;
    const [px, py, pz] = player.position;
    const near = (home && Math.max(Math.abs(x - home.x), Math.abs(z - home.z)) <= 1 + (BOX - 1) / 2 + CLEAR) || pillars().some(({ foot }) => Math.max(Math.abs(x - foot![0]), Math.abs(z - foot![2])) <= 2 + CLEAR);
    const inside = Math.abs(px! - x - 0.5) < 2 && Math.abs(pz! - z - 0.5) < 2 && py! < y + STONE + 2;
    const why = far
      ? 'Too far to read the ground'
      : soaked
        ? 'Not in water'
        : wooded
          ? 'A tree stands in the way'
          : Math.max(...grounds) - Math.min(...grounds) > UNEVEN
            ? 'The ground is too uneven'
            : near
              ? 'Too near another stone'
              : inside
                ? 'Stand clear of it'
                : rising.busy
                  ? 'Wait for the last to stand'
                  : pillars().length >= PILLARS
                    ? 'No more pillars'
                    : '';
    return { x, z, y, grounds, ok: why === '', why };
  }

  /** Draws a site's ghost: each cell of its footprint outlined on its ground, its edge bolder. */
  function outline(site: Site | undefined, color: readonly number[]) {
    const key = site ? `${site.x},${site.z},${color.join(',')},${site.grounds.join(',')}` : '';
    if (key === outlined) return;
    outlined = key;
    let n = 0;
    const segment = (from: readonly number[], to: readonly number[], width: number) => {
      tint.set([color[0]!, color[1]!, color[2]!, RIM]);
      outlines.write(n++, [...from, ...to], { width, color: tint });
    };
    site?.grounds.forEach((ground, n) => {
      const [lx, lz] = [n % 3, Math.floor(n / 3)];
      const [cx, cz, y] = [site.x - 1 + lx, site.z - 1 + lz, ground + 0.05];
      segment([cx, y, cz], [cx + 1, y, cz], lz === 0 ? EDGE : CELL);
      segment([cx + 1, y, cz], [cx + 1, y, cz + 1], lx === 2 ? EDGE : CELL);
      segment([cx + 1, y, cz + 1], [cx, y, cz + 1], lz === 2 ? EDGE : CELL);
      segment([cx, y, cz + 1], [cx, y, cz], lx === 0 ? EDGE : CELL);
    });
    outlines.shown = n;
  }

  /**
   * The field the body at `position` is in, heading along `course`: writes the way along the link
   * it heads into `out` and returns how hard it pushes, from 1 on the line to 0 at the field's edge.
   */
  function wind(position: readonly number[], course: readonly number[], out: number[]) {
    field = undefined;
    felt = time;
    for (const one of links) {
      if (!one.arrived) continue;
      const u = unit(minus(one.b.at, one.a.at));
      const along = dot(minus(position, one.a.at), u);
      if (along < 0 || along > one.length) continue;
      const strength = 1 - (apart(position, toward(one.a.at, one.b.at, along / one.length)) / FIELD.radius) ** 2;
      if (strength <= 0 || (field && strength <= field.strength)) continue;
      field = { a: one.a, b: one.b, way: dot(course, u) >= 0 ? 1 : -1, strength, along };
    }
    if (!field) return 0;
    const u = unit(minus(field.b.at, field.a.at));
    for (let axis = 0; axis < 3; axis++) out[axis] = u[axis]! * field.way;
    return field.strength;
  }

  /** Whether the land stands over the line from `from` to `to`; `skip` cells off each end are the stones' own. */
  function blocked(from: readonly number[], to: readonly number[], skip: [number, number]) {
    const length = Math.hypot(to[0]! - from[0]!, to[2]! - from[2]!);
    for (let along = skip[0]; along < length - skip[1]; along++) {
      const [x, y, z] = toward(from, to, along / length);
      if (landOf(x, z) > y + GRAZE) return true;
    }
    return false;
  }
  const skipOf = (node: Node) => (node.cells ? 3 : 8);

  /** Links a stone to every stone in range and in sight, the new links growing from it from `born` seconds on, `STAGGER` apart, nearest first. */
  function link(node: Node, born: number) {
    const made: Link[] = [];
    for (const far of nodes) {
      const length = apart(node.at, far.at);
      if (far !== node && length <= RANGE && !blocked(node.at, far.at, [skipOf(node), skipOf(far)])) made.push({ a: node, b: far, length, born, arrived: false });
    }
    made.sort((p, q) => p.length - q.length);
    made.forEach((one, n) => (one.born = born + n * STAGGER));
    links.push(...made);
    changes++;
  }

  /** The pillar the player stands on, or the one they look at within `TAKES` cells, roughly. */
  function aiming() {
    const [px, py, pz] = player.position as unknown as V3;
    const eye = player.eye;
    const ray = facing(player.yaw, player.pitch);
    let best: { node: Node; t: number } | undefined;
    for (const node of pillars()) {
      const [fx, fy, fz] = node.foot!;
      if (Math.abs(px - fx - 0.5) < 1.8 && Math.abs(pz - fz - 0.5) < 1.8 && py >= fy + STONE && py < fy + STONE + 3) return node;
      // The nearest approach of the view to the pillar's upright, a cell and a half wide and wider far off
      const [cx, cz] = [fx + 0.5 - eye[0], fz + 0.5 - eye[2]];
      const flat = Math.hypot(ray[0], ray[2]);
      const t = flat > 1e-4 ? (cx * ray[0] + cz * ray[2]) / (flat * flat) : 0;
      if (t <= 0 || t > TAKES) continue;
      const y = Math.min(fy + PILLAR_EYE, Math.max(fy, eye[1] + ray[1] * t));
      const off = Math.hypot(eye[0] + ray[0] * t - fx - 0.5, eye[1] + ray[1] * t - y, eye[2] + ray[2] * t - fz - 0.5);
      if (off < 1.6 + t * 0.03 && (!best || t < best.t)) best = { node, t };
    }
    return best?.node;
  }

  /**
   * The links a pillar set at `site` would make: to every stone in range and in sight, from its
   * light's height, as `link` makes them once it stands. Read only when the aim moves to another
   * cell or the stones change.
   */
  function previewOf({ x, y, z }: Site): Preview {
    const key = `${x},${z},${changes}`;
    if (preview?.key === key) return preview;
    const from: V3 = [x + 0.5, y + PILLAR_EYE, z + 0.5];
    const joins: V3[] = [];
    let near = false;
    for (const node of nodes) {
      const away = apart(from, node.at);
      if (away > RANGE) continue;
      near = true;
      if (!blocked(from, node.at, [3, skipOf(node)])) joins.push(node.at);
    }
    const why = joins.length ? '' : near ? 'No sight to a stone' : 'Out of reach of the stones';
    return { key, foot: [x, y, z], from, joins, why };
  }

  /** Sets a pillar at the aim, rising out of the ground, its links growing out once it stands. */
  function place() {
    const site = siteFor();
    if (!site?.ok) return;
    const { x, y, z } = site;
    // Its plinth, on a footing of stone down to under the lowest ground round it, its shaft and its lamp
    const floor = Math.min(...site.grounds) - 1;
    const plan: { at: V3; kind: number }[] = [];
    for (let up = floor; up < y + BASE; up++) for (let dz = -1; dz <= 1; dz++) for (let dx = -1; dx <= 1; dx++) plan.push({ at: [x + dx, up, z + dz], kind: Kind.stone });
    for (let up = y + BASE; up < y + STONE; up++) plan.push({ at: [x, up, z], kind: Kind.stone });
    plan.push({ at: [x, y + STONE, z], kind: Kind.lamp });
    const cells: V3[] = [];
    standing = true;
    rising.start({
      x,
      z,
      half: 1,
      pit: 1,
      cells: plan,
      crown: [x + 0.5, y + STONE + 0.5, z + 0.5],
      lay: (rubble, laid) => {
        for (const { at, kind } of plan) {
          if (blocks.get(...at) !== Kind.air) continue;
          put(...at, kind);
          if (at[1] >= y) cells.push(at);
        }
        for (const { at, kind } of rubble) if (blocks.get(...at) === Kind.air) put(...at, kind);
        unbury();
        laid();
      },
      stood: () => {
        standing = false;
        const node: Node = { at: [x + 0.5, y + PILLAR_EYE, z + 0.5], cells, foot: [x, y, z], flare: 0.8 };
        nodes.push(node);
        link(node, time + RISE);
        effects.burst([x + 0.5, y + STONE + 1, z + 0.5], { count: 70, scatter: 3, color: [1.4, 1.6, 2, 1], size: 0.25, life: 0.6 });
      },
    });
    used.place = true;
  }

  /** Takes a pillar back: its cells and its links go. */
  function take(node: Node) {
    if (field && (field.a === node || field.b === node)) field = undefined;
    for (const [x, y, z] of node.cells!) put(x, y, z, Kind.air);
    nodes.splice(nodes.indexOf(node), 1);
    links = links.filter((one) => one.a !== node && one.b !== node);
    changes++;
    used.take = true;
    effects.burst(node.at, { count: 90, scatter: 4, color: [1.2, 1.6, 2.4, 1], size: 0.3, life: 0.7 });
  }

  /**
   * Writes line `n` of `into` from `from` to `to`, at least `least` points wide and `WORLD` cells
   * wide near the eye, `pull` of the way towards the eye; a comet brightens and widens towards `hot`.
   */
  function stroke(into: Lines, n: number, from: readonly number[], to: readonly number[], eye: readonly number[], color: readonly number[], w: number, least: number, bends: number, pull: number, hot?: readonly number[]) {
    for (let k = 0; k < bends; k++) {
      const t = k / (bends - 1);
      const point = toward(toward(from, to, t), eye, pull);
      positions.set(point, k * 3);
      const grow = hot ? 1 + t * t : 1;
      widths[k] = Math.min(least * 3, Math.max(least, (WORLD * SPREAD) / Math.max(apart(point, eye), 1))) * grow;
      tints.set([...(hot ? mix(color, hot, t * t) : color.slice(0, 3)), w], k * 4);
    }
    into.write(n, positions.subarray(0, bends * 3), { width: widths.subarray(0, bends), color: tints.subarray(0, bends * 4) });
  }
  /** A link, or a ghost's line, opaque with a rim `rim` dark. */
  let ribboned = 0;
  function ribbon(from: readonly number[], to: readonly number[], eye: readonly number[], color: readonly number[], least: number, bends = BENDS, rim = RIM) {
    if (ribboned < RIBBONS) stroke(ribbons, ribboned++, from, to, eye, color, rim, least, bends, 0);
  }
  /** Light running over a link, added on top of it. */
  let glowed = 0;
  function glow(from: readonly number[], to: readonly number[], eye: readonly number[], color: readonly number[], least: number, hot?: readonly number[]) {
    if (glowed < GLOWS) stroke(glows, glowed++, from, to, eye, color, 1, least, BENDS, PULL, hot);
  }
  let dashed = 0;
  /** A preview link: a dashed ribbon as wide on screen as a link, never thinner than `PREVIEW.least` points. */
  function dash(from: readonly number[], to: readonly number[], eye: readonly number[], color: readonly number[]) {
    if (dashed < DASHES) stroke(dashes, dashed++, from, to, eye, color, PREVIEW.rim, PREVIEW.least, BENDS, 0);
  }
  /** A ring facing the eye round a stone a preview link would join. */
  function encircle(at: readonly number[], eye: readonly number[], color: readonly number[]) {
    const view = minus(at, eye);
    const radius = (Math.hypot(...view) * PREVIEW.ring) / 2;
    const forward = unit(view);
    const side = unit([forward[2]!, 0, -forward[0]!]);
    const up = [side[1]! * forward[2]! - side[2]! * forward[1]!, side[2]! * forward[0]! - side[0]! * forward[2]!, side[0]! * forward[1]! - side[1]! * forward[0]!];
    const point = (k: number) => {
      const a = (k / PREVIEW.segments) * Math.PI * 2;
      return at.map((v, axis) => v + (side[axis]! * Math.cos(a) + up[axis]! * Math.sin(a)) * radius);
    };
    for (let k = 0; k < PREVIEW.segments; k++) ribbon(point(k), point(k + 1), eye, color, PREVIEW.least, 2, PREVIEW.rim);
  }
  let balled = 0;
  function bead(position: readonly number[], eye: readonly number[], glow: number, color: readonly number[], size = 0.008) {
    if (balled < BALLS) set.write(balls[balled++]!, { position: position as V3, scale: Math.max(0.5, apart(position, eye) * size), glow, tint: color as V3 });
  }
  /** The ghost of a pillar set at `foot`: the outlines of its plinth and its shaft. */
  function ghost([x, y, z]: V3, eye: readonly number[], color: readonly number[]) {
    outlineBox([x - 1, y, z - 1], [x + 2, y + BASE, z + 2], eye, color);
    outlineBox([x, y + BASE, z], [x + 1, y + STONE, z + 1], eye, color);
  }
  function outlineBox([x0, y, z0]: V3, [x1, y1, z1]: V3, eye: readonly number[], color: readonly number[]) {
    for (const level of [y, y1]) {
      ribbon([x0, level, z0], [x1, level, z0], eye, color, 4, 2, PREVIEW.rim);
      ribbon([x1, level, z0], [x1, level, z1], eye, color, 4, 2, PREVIEW.rim);
      ribbon([x1, level, z1], [x0, level, z1], eye, color, 4, 2, PREVIEW.rim);
      ribbon([x0, level, z1], [x0, level, z0], eye, color, 4, 2, PREVIEW.rim);
    }
    for (const [cx, cz] of [[x0, z0], [x1, z0], [x1, z1], [x0, z1]] as const) ribbon([cx, y, cz], [cx, y1, cz], eye, color, 4, 2, PREVIEW.rim);
  }

  return {
    nodes,
    renderer: set.renderer(),
    ribbons: [ribbons.drawing, dashes.drawing, outlines.drawing],
    /** What stands up, block by block, until it is laid into the land. */
    rising: rising.renderer,
    /** The field's light, added after the sky. */
    overSky: [glows.drawing],

    wind,

    /** E pressed: takes back the pillar aimed at at once; else holds a pillar's ghost at the aim until `release`. */
    hold() {
      const node = aiming();
      if (node) take(node);
      else placing = true;
    },

    /** E let go: sets the held pillar at the aim. */
    release() {
      if (!placing) return;
      placing = false;
      place();
    },

    /** Drops a held pillar without setting it; says whether one was held. */
    cancel() {
      const was = placing;
      placing = false;
      return was;
    },

    /** The monument, once it stands. */
    get home() {
      return home;
    },

    /** Where the view would set a pillar now, whether it may, and how many stones it would link to: for a test or the console. */
    aim() {
      const site = siteFor();
      const joins = site?.ok ? previewOf(site).joins.length : 0;
      return site && { x: site.x, y: site.y, z: site.z, ok: site.ok, why: site.why, joins };
    },

    /** Whether a pillar stands up now. */
    get standing() {
      return standing;
    },

    /** A line for the corner: the links a pillar set at the aim would make, or why it may not stand there. */
    get note() {
      if (!aimSite) return '';
      if (!aimSite.ok) return aimSite.why;
      const joins = preview?.joins.length ?? 0;
      return joins ? `links to ${joins}` : preview!.why;
    },

    /** A key the player needs now and has not used yet, as a short line, or none. */
    get prompt() {
      if (aimed && !used.take) return 'E  take back';
      if (placing) return 'Let go of E  place it · right click  cancel';
      if (!used.place) return 'Hold E  place a pillar';
      return '';
    },

    update(dt: number, eye: readonly number[]) {
      time += dt;
      if (!home) site();
      if (raising) {
        // The player stands on the monument's top until its cells are laid under them and the
        // volume holds them, which can come frames after the stamp when the land is still arriving
        player.position.splice(0, 3, ...raising.top);
        player.velocity.fill(0);
        const [x, y, z] = raising.top.map(Math.floor) as V3;
        if (raising.laid && blocks.holds(x, z) && blocks.solid(x, y - 1, z)) {
          raising = undefined;
          unbury();
        }
      }
      aimed = placing ? undefined : aiming();
      aimSite = placing ? siteFor() : undefined;
      preview = aimSite?.ok ? previewOf(aimSite) : undefined;
      outline(aimSite, !aimSite?.ok ? UNFIT : preview!.joins.length ? GHOST : UNLIT);

      ribboned = glowed = dashed = balled = 0;
      // Each link grown out from where it was made, flashing as it arrives
      for (const one of links) {
        const grown = ease(Math.min(1, Math.max(0, (time - one.born) / GROW)));
        if (grown <= 0) continue;
        if (!one.arrived && grown >= 1) {
          one.arrived = true;
          one.b.flare = Math.max(one.b.flare, 0.5);
          effects.burst(one.b.at, { count: 40, scatter: 3, color: [5, 3, 1.2, 1], size: 0.3, life: 0.5 });
        }
        const end = toward(one.a.at, one.b.at, grown);
        const fresh = Math.min(1, Math.max(0, (time - one.born - GROW) / 0.5));
        ribbon(one.a.at, end, eye, mix(FRESH, JOINED, fresh), 3.5);
        if (grown < 1) bead(end, eye, 120, WHITE, 0.006);
      }
      const core = rising.update(dt);
      if (core) bead(core, eye, 10, STARRY, 0.006);
      // The links the pillar at the aim would make, dashed from where its light would stand
      if (preview) {
        ghost(preview.foot, eye, preview.joins.length ? GHOST : UNLIT);
        for (const to of preview.joins) {
          dash(preview.from, to, eye, JOINS);
          encircle(to, eye, JOINS);
        }
      }

      // A field felt: the link glows around the body, and streaks run along it the way it pushes
      if (field && time - felt < 0.1) {
        const { a, b, way, strength, along } = field;
        const length = apart(a.at, b.at);
        const at = (s: number) => toward(a.at, b.at, Math.max(0, Math.min(length, s)) / length);
        const [glowing, hot] = [TRAIL.map((v) => v * 0.4 * strength), HOT.map((v) => v * strength)];
        glow(at(along + 60), at(along), eye, glowing, 4, hot);
        glow(at(along - 60), at(along), eye, glowing, 4, hot);
        const phase = (((time * 60 * way) % 14) + 14) % 14;
        for (let mark = Math.floor((along - 90) / 14) * 14 + phase; mark < along + 90; mark += 14) {
          if (mark < 0 || mark + 5 > length) continue;
          glow(at(mark), at(mark + 5), eye, STREAK.map((v) => v * strength), 2.5);
        }
      }

      // Each stone's light: the monument burns, a pillar glows; the one E would take back shimmers
      nodes.forEach((node, n) => {
        node.flare = Math.max(0, node.flare - dt * 1.2);
        const away = apart(node.at, eye);
        const shimmer = node === aimed ? 0.5 + 0.5 * Math.sin(time * 12) : 0;
        const [bright, radius] = node.cells ? [2.4, Math.max(0.35, away * 0.005)] : [6, Math.max(1, away * 0.0042)];
        set.write(lights[n]!, {
          position: node.at,
          scale: radius * (1 + 0.6 * node.flare + 0.4 * shimmer),
          glow: bright * (1 + 3 * node.flare * node.flare) + 4 * shimmer,
          tint: (node === aimed ? WHITE : WARM) as unknown as V3,
        });
      });
      for (let n = nodes.length; n < lights.length; n++) set.write(lights[n]!, { scale: 0 });
      for (let n = balled; n < BALLS; n++) set.write(balls[n]!, { scale: 0 });
      set.flush();
      ribbons.shown = ribboned;
      glows.shown = glowed;
      dashes.shown = dashed;
    },

    /** The link whose field the player felt last step, and how hard, if any. */
    get field() {
      return field && time - felt < 0.1 ? { a: nodes.indexOf(field.a), b: nodes.indexOf(field.b), strength: field.strength } : undefined;
    },

    /** The links, for a look from the console or a test. */
    debug: () => ({ links: links.map(({ a, b, length, arrived }) => ({ a: nodes.indexOf(a), b: nodes.indexOf(b), length: Math.round(length), arrived })) }),

    destroy() {
      set.destroy();
      pool.destroy();
      ribbons.destroy();
      glows.destroy();
      dashes.destroy();
      outlines.destroy();
      rising.destroy();
    },
  };
}

/**
 * The monument's stamp: a stone core from `base` to `top`, with a stair of single cells round its
 * ring from the highest ground beside it to the top. `ring` gives the ground at a cell of the 11 by 11 box.
 */
function shapeOf(x: number, z: number, base: number, top: number, ring: (lx: number, lz: number) => number): Shape {
  const half = (BOX - 1) / 2;
  const tall = top - base;
  const bits = new Uint32Array(Math.ceil((BOX * BOX * tall) / 32));
  const mark = (lx: number, y: number, lz: number) => {
    const bit = lx + BOX * (lz + BOX * (y - base));
    bits[bit >> 5]! |= 1 << (bit & 31);
  };
  const inset = (BOX - CORE) / 2;
  for (let y = base; y < top; y++) for (let lz = inset; lz < BOX - inset; lz++) for (let lx = inset; lx < BOX - inset; lx++) mark(lx, y, lz);
  // The ring of cells around the core, in order round it
  const around: [number, number][] = [];
  for (let n = 0; n < BOX - 1; n++) around.push([n, 0]);
  for (let n = 0; n < BOX - 1; n++) around.push([BOX - 1, n]);
  for (let n = BOX - 1; n > 0; n--) around.push([n, BOX - 1]);
  for (let n = BOX - 1; n > 0; n--) around.push([0, n]);
  let first = 0;
  around.forEach(([lx, lz], n) => {
    if (ring(lx, lz) > ring(...around[first]!)) first = n;
  });
  const foot = Math.max(base, ring(...around[first]!));
  for (let step = 0; foot + step < top; step++) {
    const [lx, lz] = around[(first + step) % around.length]!;
    mark(lx, foot + step, lz);
  }
  return { min: [x - half, base, z - half], size: [BOX, tall, BOX], kind: Kind.stone, mode: Mode.all, bits };
}
