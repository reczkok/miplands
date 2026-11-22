import { Mode, type Shape } from './blocks.ts';
import { type Land, PITCHES, plan as planBuilding, styleAt } from './buildings.ts';
import { Kind } from './cells.ts';
import { type Edge, type Row, shapeOver } from './edges.ts';
import { cellOf, houseOf, middleOf, pointOf, STYLES, type House, type Plot, type Style } from './houses.ts';

/**
 * What a town lays when it founds another, planned as `buildings.plan` plans a building:
 * - A gable: the gable end of a house in the town's own paint, standing on two trestles beside its
 *   square, the offer to found. Every style paints it after its own tradition: falu-red boards under
 *   crossed bargeboards with dragon heads in the woods (Norwegian stabbur), a white sunburst under a
 *   spike finial on the meadow (Zakopane), green boards, an hourglass band and an owl board under a
 *   makelaar on the coast (Frisian), friezes and a rosette under toothed bargeboards high up and in the
 *   snow (Bernese), and on dry ground a stepped adobe parapet with a sun disc over a fret band (Pueblo).
 * - A hearthstone: a flat stone set in the ground at the new town's hearth, a small fire ring on it.
 * - The first house: a cottage in the founding town's style, one storey, raised round the gable, its
 *   front the gable, facing the hearthstone and the way the party came.
 * Cells carry each piece from afar; boxes on a quarter-cell grid carry its paint and carving near.
 */

type V2 = readonly [number, number];
type V3 = [number, number, number];

export type FoundingKind = 'gable' | 'hearthstone' | 'first';

/** A gable end as it stands alone or in a house's front, in its own cells: across, up from its tie beam, and back. */
export interface Panel {
  style: Style;
  /** Cells across, and the house's roof pitch it fits. */
  width: number;
  pitch: number;
  /** Each column's height in cells, the tie beam's row included. */
  tops: number[];
  /** The kind its cells are laid in, close to its paint from afar. */
  kind: number;
  /** Its paint on the front face, which looks towards back -1, and on the back face. */
  face: Row[];
  back: Row[];
  /** Its bargeboards, end boards and finial, as it stands alone. */
  trim: Row[];
  /** Boxes standing in for its cells while it is carried. */
  body: Row[];
}

/** Where a panel stands: the world point of its local corner (0, 0, 0), and its turn about the vertical. */
export interface Frame {
  at: V3;
  yaw: number;
}

/** What a piece lays, as an edge does, and what made it: the gable's panel and frame, the first house's plot. */
export interface Form extends Edge {
  panel?: Panel;
  frame?: Frame;
  plot?: Plot;
  house?: House;
}

/** Where a piece goes. */
export interface Founding {
  land: Land;
  /** The gable's foot beside the square, the hearthstone, or the hearthstone the first house rises behind. */
  x: number;
  z: number;
  /** The square the gable faces; the way the party came, for the hearthstone and the first house. */
  toward: V2;
  /** The founding town's style; else the land's at `toward`. */
  style?: Style;
  /** The gable the party carries, for the first house. */
  panel?: Panel;
}

/** Plans a founding piece of a kind at a site. Returns what to stamp and dress. */
export function plan(kind: FoundingKind, site: Founding, random: () => number): Form {
  if (kind === 'gable') return gable(site);
  if (kind === 'hearthstone') return hearthstone(site, random);
  return first(site, random);
}

/** The rows of a panel standing in a frame, in the world. */
export function placed(rows: readonly Row[], frame: Frame): Row[] {
  const [c, s] = [Math.cos(frame.yaw), Math.sin(frame.yaw)];
  return rows.map((row) => {
    const [u, y, v] = row.at;
    return { ...row, at: [frame.at[0] + u * c + v * s, frame.at[1] + y, frame.at[2] - u * s + v * c], yaw: frame.yaw + row.yaw };
  });
}

/** A plot's frame: its local corner at height `y`, its across along the panel's. */
const frameOf = (plot: Plot, y: number): Frame => {
  const [x, z] = pointOf(plot, 0, 0);
  return { at: [x, y, z], yaw: (-plot.facing * Math.PI) / 2 };
};

/** The facing whose front looks from a point towards another. */
const facingTo = (fx: number, fz: number, tx: number, tz: number) => {
  const [dx, dz] = [tx - fx, tz - fz];
  return (Math.abs(dx) > Math.abs(dz) ? (dx > 0 ? 1 : 3) : dz > 0 ? 2 : 0) as Plot['facing'];
};

const WHITE: V3 = [0.62, 0.6, 0.54];
const TAR: V3 = [0.03, 0.02, 0.015];
const FALU: V3 = [0.3, 0.045, 0.025];
const FALU_DARK: V3 = [0.19, 0.03, 0.018];
const HONEY: V3 = [0.32, 0.17, 0.07];
const HONEY_DARK: V3 = [0.2, 0.1, 0.04];
const GREEN: V3 = [0.02, 0.11, 0.05];
const GREEN_DARK: V3 = [0.012, 0.07, 0.033];
const BROWN: V3 = [0.12, 0.06, 0.028];
const BROWN_LIGHT: V3 = [0.17, 0.09, 0.042];
const RED: V3 = [0.4, 0.05, 0.03];
const BLUE: V3 = [0.04, 0.1, 0.28];
const PLASTER: V3 = [0.56, 0.4, 0.25];
const OXIDE: V3 = [0.24, 0.06, 0.03];
const TURQUOISE: V3 = [0.03, 0.3, 0.26];
const TIN: V3 = [0.3, 0.3, 0.3];
/** The cells' colours, for the boxes that stand in for them in flight. */
const CELL: Partial<Record<number, V3>> = { [Kind.plank]: [0.2, 0.12, 0.065], [Kind.tile]: [0.34, 0.1, 0.055], [Kind.adobe]: [0.5, 0.33, 0.19] };

/** Quarter-cell paint. */
const PX = 4;

/**
 * A style's paint at a point of its face: `x` across and `y` up in cells, `top` the height of the
 * column at `x`, `side` the heights of its neighbours, `c` the middle across and `t` the middle's height.
 */
type Paint = (x: number, y: number, top: number, side: readonly [number, number], c: number, t: number) => V3;

/** Within a quarter cell of the face's top or of a step down to a lower neighbour. */
const edged = (x: number, y: number, top: number, side: readonly [number, number]) => {
  const f = x - Math.floor(x);
  return top - y < 0.25 || (f < 0.25 && side[0] <= y) || (f > 0.75 && side[1] <= y);
};

const PAINTS: Record<Style, Paint> = {
  // Falu-red board and batten, trimmed white along its steps, a white diamond vent under the apex
  woods: (x, y, top, side, c, t) => {
    if (edged(x, y, top, side)) return WHITE;
    const d = Math.abs(x - c) + Math.abs(y - t * 0.62);
    if (d < 0.3) return TAR;
    if (d < 0.6) return WHITE;
    return x % 0.75 < 0.25 ? FALU_DARK : FALU;
  },
  // A row of white teeth along the beam, and over it the boards laid as a sunburst from a white half sun, trimmed white
  meadow: (x, y, top, side, c) => {
    if (y < 1) return y > 0.5 && Math.abs((x % 0.5) - 0.25) * 2 < y - 0.5 ? WHITE : HONEY_DARK;
    if (edged(x, y, top, side)) return WHITE;
    const [dx, dy] = [x - c, y - 1];
    const r = Math.hypot(dx, dy);
    if (r < 0.7) return WHITE;
    if (r < 0.95) return HONEY_DARK;
    return Math.floor(Math.atan2(dy, dx) / (Math.PI / 11)) % 2 === 0 ? HONEY : HONEY_DARK;
  },
  // Green boards, white trim, a white hourglass band along the beam and a white owl board with its hole under the apex
  coast: (x, y, top, side, c, t) => {
    if (y < 1) return Math.abs((x % 1) - 0.5) < Math.abs(y - 0.5) * 0.9 ? GREEN : WHITE;
    if (edged(x, y, top, side)) return WHITE;
    const r = Math.hypot(x - c, y - (t - 1.1));
    if (r < 0.25) return TAR;
    if (r < 0.6) return WHITE;
    return x % 0.5 < 0.25 ? GREEN_DARK : GREEN;
  },
  high: swiss(RED),
  snow: swiss(BLUE),
  // Plaster, whitewashed along its steps, a turquoise line over a stepped fret along the beam, and a sun
  dry: (x, y, top, side, c) => {
    if (edged(x, y, top, side)) return WHITE;
    if (y < 1) {
      if (y > 0.75) return TURQUOISE;
      const step = Math.floor(Math.abs((x % 1.5) - 0.75) * 4);
      return y > 0.25 && Math.floor((y - 0.25) * 4) <= 1 - step ? OXIDE : PLASTER;
    }
    // The sun a solid disc in the parapet's broad middle, under its top step
    if (Math.hypot(x - c, y - 2) < 0.66) return OXIDE;
    return PLASTER;
  },
};

/** Bernese paint: laps of brown boards, a chequer frieze along the beam, a dentil frieze across the gable and a rosette over it, in a canton's colour. */
function swiss(accent: V3): Paint {
  return (x, y, _top, _side, c, t) => {
    if (y > 0.25 && y < 0.75) return (Math.floor(x * 4) + Math.floor(y * 4)) % 2 === 0 ? WHITE : accent;
    if (y > 2 && y < 2.25) return WHITE;
    if (y > 2.25 && y < 2.5) return Math.floor(x * 4) % 2 === 0 ? accent : WHITE;
    const [dx, dy] = [x - c, y - Math.max(3.3, t * 0.62)];
    const r = Math.hypot(dx, dy);
    if (r < 0.2) return accent;
    if (r < 0.55) return Math.cos(Math.atan2(dy, dx) * 6) > -0.2 ? WHITE : BROWN_LIGHT;
    if (r < 0.7) return accent;
    return y % 0.5 < 0.25 ? BROWN : BROWN_LIGHT;
  };
}

/** Each style's bargeboards, cells and finial. */
const TRIMS: Record<Style, { color: V3; kind: number; teeth?: boolean; finial: 'dragons' | 'spike' | 'makelaar' | 'none' }> = {
  woods: { color: WHITE, kind: Kind.tile, finial: 'dragons' },
  meadow: { color: HONEY_DARK, kind: Kind.plank, finial: 'spike' },
  coast: { color: WHITE, kind: Kind.plank, finial: 'makelaar' },
  high: { color: BROWN, kind: Kind.plank, teeth: true, finial: 'none' },
  snow: { color: BROWN, kind: Kind.plank, teeth: true, finial: 'none' },
  dry: { color: PLASTER, kind: Kind.adobe, finial: 'none' },
};

const box = (at: V3, size: V3, color: V3, roughness = 0.85): Row => ({ at, size, yaw: 0, color, roughness });

/**
 * The gable end of a style's house seven across: under a pitched roof the cells its gable takes
 * over the tie beam, as `houseOf` lays them under the style's steepest pitch and its eaves; on dry
 * ground a parapet stepped up to the middle in pairs.
 */
export function panelOf(style: Style): Panel {
  const width = 7;
  const look = STYLES[style];
  const pitch = Math.max(...PITCHES[style]);
  const tops = Array.from({ length: width }, (_, a) => {
    if (look.flat) return 2 + Math.floor((Math.min(a, width - 1 - a) + 1) / 2);
    const e = Math.min(a + look.eave, width - 1 + look.eave - a);
    const heightAt = (e: number) => Math.floor(e * pitch + 1e-6);
    return 1 + Math.min(heightAt(e - 1) + 1, heightAt(e));
  });
  const trims = TRIMS[style];
  const paint = PAINTS[style];
  const c = width / 2;
  const t = Math.max(...tops);
  const sides = (a: number): [number, number] => [tops[a - 1] ?? 0, tops[a + 1] ?? 0];
  const face = painted(tops, (x, y) => paint(x, y, tops[Math.floor(x)]!, sides(Math.floor(x)), c, t), -0.03, 0);
  const back = painted(tops, (x, y) => paint(width - x, y, tops[Math.floor(x)]!, sides(Math.floor(x)), c, t), 1, 1.03);
  const trim: Row[] = [];
  if (!look.flat) {
    // A cap along each step, boards up each rise to it, and end boards down the panel's ends
    for (let a = 0; a < width; a++) {
      const [x0, x1] = [a === 0 ? -0.15 : a, a === width - 1 ? width + 0.15 : a + 1];
      trim.push(box([(x0 + x1) / 2, tops[a]! + 0.15, 0.5], [x1 - x0, 0.3, 1.3], trims.color));
      if (trims.teeth) for (let k = 0; k < 4; k++) for (const v of [-0.1, 1.1]) trim.push(box([a + 0.125 + k * 0.25, tops[a]! - 0.07, v], [0.12, 0.14, 0.1], trims.color));
      for (const [b, other] of [[a, tops[a - 1] ?? 0], [a + 1, tops[a + 1] ?? 0]] as const) {
        if (other >= tops[a]!) continue;
        const out = b === a ? -0.075 : 0.075;
        trim.push(box([b + out, (other + tops[a]! + 0.3) / 2, 0.5], [0.15, tops[a]! - other + 0.3, 1.3], trims.color));
      }
    }
  }
  trim.push(...finial(trims.finial, c, t + 0.3, 0.5));
  const color = CELL[trims.kind]!;
  const body = tops.map((top, a) => box([a + 0.5, top / 2, 0.5], [1, top, 1], color, 0.9));
  return { style, width, pitch, tops, kind: trims.kind, face, back, trim, body };
}

/** Paint over a panel's face between `v0` and `v1`, a box for each run of a colour, runs of the same span stacked into one. */
function painted(tops: readonly number[], paint: (x: number, y: number) => V3, v0: number, v1: number): Row[] {
  const rows: Row[] = [];
  const across = tops.length * PX;
  let open = new Map<string, Row>();
  for (let j = 0; j < Math.max(...tops) * PX; j++) {
    const y = (j + 0.5) / PX;
    const next = new Map<string, Row>();
    const inside = (i: number) => tops[Math.floor(i / PX)]! > y;
    for (let i = 0; i < across; ) {
      if (!inside(i)) {
        i++;
        continue;
      }
      const color = paint((i + 0.5) / PX, y);
      let k = i + 1;
      while (k < across && inside(k) && paint((k + 0.5) / PX, y) === color) k++;
      const key = `${i},${k},${color.join()}`;
      const below = open.get(key);
      if (below) {
        below.size[1] += 1 / PX;
        below.at[1] += 0.5 / PX;
        next.set(key, below);
      } else {
        const row = box([(i + k) / 2 / PX, y, (v0 + v1) / 2], [(k - i) / PX, 1 / PX, v1 - v0], color);
        rows.push(row);
        next.set(key, row);
      }
      i = k;
    }
    open = next;
  }
  return rows;
}

/**
 * A finial over the apex at `c, y`, its middle at back `v`: crossed bargeboards running on past the
 * ridge to dragon heads, a tin spike with a cross bar and a ball, or a makelaar board with a crown.
 */
function finial(kind: (typeof TRIMS)[Style]['finial'], c: number, y: number, v: number): Row[] {
  const rows: Row[] = [];
  if (kind === 'dragons') {
    for (const side of [-1, 1]) {
      for (let k = 0; k < 4; k++) rows.push(box([c + side * (0.55 - k * 0.32), y + 0.16 + k * 0.32, v], [0.34, 0.34, 0.3], WHITE));
      const end = c + side * (0.55 - 4 * 0.32);
      rows.push(box([end - side * 0.1, y + 1.45, v], [0.5, 0.36, 0.34], WHITE));
      rows.push(box([end - side * 0.42, y + 1.38, v], [0.16, 0.08, 0.1], RED));
      rows.push(box([end - side * 0.06, y + 1.52, v + 0.18], [0.07, 0.07, 0.02], TAR));
      rows.push(box([end - side * 0.06, y + 1.52, v - 0.18], [0.07, 0.07, 0.02], TAR));
    }
  } else if (kind === 'spike') {
    rows.push(box([c, y + 0.7, v], [0.16, 1.4, 0.16], TIN));
    rows.push(box([c, y + 0.75, v], [0.7, 0.12, 0.12], TIN));
    rows.push(box([c, y + 1.1, v], [0.42, 0.12, 0.12], TIN));
    rows.push(box([c, y + 1.5, v], [0.28, 0.28, 0.28], TIN, 0.5));
  } else if (kind === 'makelaar') {
    rows.push(box([c, y + 0.6, v], [0.36, 1.2, 0.12], WHITE));
    rows.push(box([c, y + 1.3, v], [0.6, 0.2, 0.14], GREEN));
    rows.push(box([c, y + 1.5, v], [0.36, 0.2, 0.14], GREEN));
    rows.push(box([c, y + 1.68, v], [0.16, 0.16, 0.14], WHITE));
  }
  return rows;
}

/** How far the gable's paint shows: it is the town's one sign that it will found another, read from the air. */
const SIGN = 400;
const TRESTLE: V3 = [0.26, 0.17, 0.09];

/**
 * The town's gable on two trestles beside its square, its front towards the square, a cell over
 * the ground: each trestle a beam across under the panel on two pairs of splayed legs.
 */
function gable(site: Founding): Form {
  const { land, toward } = site;
  const style = site.style ?? styleAt(land, toward[0], toward[1]);
  const panel = panelOf(style);
  const W = panel.width;
  const plot: Plot = { x: 0, z: 0, width: W, depth: 1, facing: facingTo(site.x, site.z, toward[0], toward[1]), storeys: 1, walls: 'timber', door: 0, chimney: 0 };
  const [mx, mz] = middleOf(plot);
  Object.assign(plot, { x: Math.round(site.x - mx), z: Math.round(site.z - mz) });
  let high = -Infinity;
  for (let v = -1; v <= 1; v++) for (let u = 0; u < W; u++) high = Math.max(high, land.ground(...cellOf(plot, u, v)));
  const foot = high + 1;
  const trestles: Row[] = [];
  for (const u of [1, W - 2]) {
    trestles.push(box([u + 0.5, -0.13, 0.5], [0.3, 0.26, 2.6], TRESTLE));
    for (const v of [-0.4, 1.4]) {
      const bottom = land.ground(...cellOf(plot, u, Math.round(v - 0.5))) - foot;
      const length = (-0.26 - bottom) / Math.cos(0.3);
      for (const side of [-1, 1]) trestles.push({ ...box([u + 0.5 + side * (0.08 + length * Math.sin(0.3) * 0.5), -0.26 - length * Math.cos(0.3) * 0.5, v], [0.12, length, 0.12], TRESTLE), tilt: side * 0.3 });
    }
  }
  const cells: V3[] = [];
  panel.tops.forEach((top, u) => {
    const [x, z] = cellOf(plot, u, 0);
    for (let y = 0; y < top; y++) cells.push([x, foot + y, z]);
  });
  const frame = frameOf(plot, foot);
  const [cx, cz] = pointOf(plot, W / 2, 0.5);
  const t = Math.max(...panel.tops);
  return {
    shapes: [shapeOver(cells, panel.kind, Mode.all)],
    rows: placed([...panel.face, ...panel.back, ...panel.trim, ...trestles], frame),
    shows: SIGN,
    at: [cx, foot + t / 2, cz],
    marks: { lift: [cx, foot + t / 2, cz], apex: [cx, foot + t, cz] },
    panel,
    frame,
  };
}

/** The land's own stone for a hearth's flags: grey, or on red rock its dark sandstone. */
const STONE: V3 = [0.055, 0.052, 0.047];
const RED_STONE: V3 = [0.13, 0.05, 0.025];
const ASH: V3 = [0.05, 0.047, 0.044];
const CHARRED: V3 = [0.06, 0.04, 0.03];
const EMBER: V3 = [0.42, 0.1, 0.02];
const POLE: V3 = [0.2, 0.13, 0.07];
/** Each style's pennant, in its gable's two colours. */
const PENNANTS: Record<Style, readonly [V3, V3]> = {
  woods: [FALU, WHITE],
  meadow: [WHITE, HONEY],
  coast: [GREEN, WHITE],
  high: [RED, WHITE],
  snow: [BLUE, WHITE],
  dry: [TURQUOISE, OXIDE],
};

/**
 * A hearthstone: three cells square of bare trodden earth set level at the ground's middle, filled
 * under and cut clear over; on it a ring of the land's own stone round a small fire of three logs
 * on its ash, and round that, past a hand of bare earth, flags of the same stone set into the
 * ground, irregular and gapped; and at a corner the stake, a pole with a pennant in the founding
 * town's colours.
 */
function hearthstone(site: Founding, random: () => number): Form {
  const { land } = site;
  const [x, z] = [Math.floor(site.x), Math.floor(site.z)];
  const g = land.ground(x, z);
  const bare: V3[] = [];
  const fill: V3[] = [];
  const clear: V3[] = [];
  let red = 0;
  for (let dz = -1; dz <= 1; dz++) {
    for (let dx = -1; dx <= 1; dx++) {
      const [cx, cz] = [x + dx, z + dz];
      const here = land.ground(cx, cz);
      if (land.surface(cx, cz) === Kind.clay) red++;
      bare.push([cx, g - 1, cz]);
      for (let y = here; y < g - 1; y++) fill.push([cx, y, cz]);
      for (let y = g; y < here + 2; y++) clear.push([cx, y, cz]);
    }
  }
  const shapes: Shape[] = [];
  if (clear.length) shapes.push(shapeOver(clear, Kind.air, Mode.all));
  if (fill.length) shapes.push(shapeOver(fill, Kind.cobble, Mode.all));
  shapes.push(shapeOver(bare, Kind.path, Mode.all));
  const [mx, mz] = [x + 0.5, z + 0.5];
  const stone = red > 4 ? RED_STONE : STONE;
  const tone = (by: number): V3 => [stone[0] * by, stone[1] * by, stone[2] * by];
  const rows: Row[] = [];
  // The flags round the ring, a hand of bare earth in from them, each its own size, turn and tone
  for (let n = 0; n < 9; n++) {
    const b = (n / 9) * Math.PI * 2 + (random() - 0.5) * 0.4;
    const out = 1.12 + random() * 0.18;
    const [w, d] = [0.5 + random() * 0.3, 0.32 + random() * 0.18];
    rows.push({ at: [mx + Math.cos(b) * out, g + 0.02, mz + Math.sin(b) * out], size: [d, 0.05, w], yaw: -b + (random() - 0.5) * 0.5, color: tone(0.8 + random() * 0.5), roughness: 0.9 });
  }
  const top = g;
  for (let n = 0; n < 9; n++) {
    const b = (n / 9) * Math.PI * 2 + random() * 0.3;
    const size = 0.24 + random() * 0.1;
    rows.push({ at: [mx + Math.cos(b) * 0.72, top + size * 0.4, mz + Math.sin(b) * 0.72], size: [size, size * 0.8, size * 0.9], yaw: b, color: tone(0.8 + random() * 0.5), roughness: 0.9 });
  }
  rows.push({ at: [mx, top + 0.015, mz], size: [1.05, 0.03, 1.05], yaw: 0, color: ASH, roughness: 0.95 });
  for (let n = 0; n < 3; n++) {
    const b = (n / 3) * Math.PI * 2 + random() * 0.4;
    rows.push({ at: [mx + Math.cos(b) * 0.16, top + 0.1 + n * 0.05, mz + Math.sin(b) * 0.16], size: [0.7, 0.15, 0.15], yaw: -b, color: CHARRED, roughness: 0.95 });
  }
  for (let n = 0; n < 4; n++) rows.push({ at: [mx + (random() - 0.5) * 0.4, top + 0.05, mz + (random() - 0.5) * 0.4], size: [0.1, 0.06, 0.1], yaw: random() * 3, color: EMBER, roughness: 0.9 });
  // The stake at the corner furthest from the way the party came, its pennant stepped to a point
  const style = site.style ?? styleAt(land, site.toward[0], site.toward[1]);
  const [cx, cz] = [Math.sign(x + 0.5 - site.toward[0]) || 1, Math.sign(z + 0.5 - site.toward[1]) || 1];
  const [px, pz] = [mx + cx * 1.2, mz + cz * 1.2];
  const yaw = Math.atan2(-cz, cx) - Math.PI / 4;
  rows.push({ at: [px, g + 1.3, pz], size: [0.14, 2.6, 0.14], yaw, color: POLE, roughness: 0.9 });
  const [a, b] = PENNANTS[style];
  for (let n = 0; n < 4; n++) {
    const length = 1 - n * 0.22;
    rows.push({ at: [px + Math.cos(yaw) * (0.07 + length / 2), g + 2.5 - n * 0.16, pz - Math.sin(yaw) * (0.07 + length / 2)], size: [length, 0.16, 0.04], yaw, color: n % 2 === 0 ? a : b, roughness: 0.85 });
  }
  return { shapes, rows, shows: SIGN, at: [mx, g, mz], marks: { fire: [mx, top + 0.2, mz], hearth: [mx, g, mz], stake: [px, g + 2.6, pz] } };
}

/**
 * The first house: a cottage of one storey in the founding town's style, built of the timber the
 * party carried, standing nine cells past the hearthstone from the way the party came, its front
 * the gable it carried, towards the hearthstone.
 */
function first(site: Founding, random: () => number): Form {
  const { land } = site;
  const panel = site.panel ?? panelOf(site.style ?? styleAt(land, site.toward[0], site.toward[1]));
  const [ax, az] = [site.x - site.toward[0], site.z - site.toward[1]];
  const away = Math.hypot(ax, az) || 1;
  const [hx, hz] = [site.x + (ax / away) * 9, site.z + (az / away) * 9];
  const plot = planBuilding('cottage', { x: hx, z: hz, toward: [site.x, site.z], land, materials: { logs: true, stone: false, reed: false }, style: panel.style, gable: { width: panel.width, pitch: panel.pitch } }, random);
  const house = houseOf(plot, land.ground, plot.roof!);
  const look = STYLES[panel.style];
  // The panel's tie beam is the front wall's top course, or on a flat roof the roof's front row
  const foot = look.flat ? house.eave : house.eave - 1;
  const cells: V3[] = [];
  panel.tops.forEach((top, u) => {
    const [x, z] = cellOf(plot, u, 0);
    for (let y = 0; y < top; y++) cells.push([x, foot + y, z]);
  });
  const frame = frameOf(plot, foot);
  const rows = placed(panel.face, frame);
  if (!look.flat) {
    // The finial on the ridge's end, over the roof's front overhang
    const mid = Math.floor((panel.width - 1) / 2);
    const e = Math.min(mid + look.eave, panel.width - 1 + look.eave - mid);
    const ridge = house.eave + Math.floor(e * panel.pitch + 1e-6) + 1;
    rows.push(...placed(finial(TRIMS[panel.style].finial, panel.width / 2, ridge - foot, 0.5 - Math.min(look.eave, 1)), frame));
  }
  // The gable's cells, not a window, where `houseOf` would light one
  const panelled = new Set(cells.map(([x, y, z]) => `${x},${y},${z}`));
  house.windows = house.windows.filter(({ cell }) => !panelled.has(cell.join()));
  const [cx, cz] = middleOf(plot);
  const [gx, gz] = pointOf(plot, panel.width / 2, 0);
  return {
    shapes: [...house.shapes, shapeOver(cells, panel.kind, Mode.all)],
    rows,
    shows: SIGN,
    at: [cx, house.floor, cz],
    marks: { door: house.door, apex: [gx, foot + Math.max(...panel.tops), gz] },
    panel,
    frame,
    plot,
    house,
  };
}
