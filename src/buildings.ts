import { Kind, SEA } from './cells.ts';
import { cellOf, dwelt, middleOf, STYLES, type Base, type Plot, type Style, type Use, type Walls } from './houses.ts';
import { ALPINE, SNOW } from './land.ts';

/**
 * The seam between what a town needs and how it is built: the town decides a use and a place,
 * `plan` fits the building to it. The land round the point it faces, a town's hearth, sets its style, the materials and roof of
 * its biome; the ground under it sets its base, footings stepped down a slope, a byre storey cut
 * into a bank, or stilts where it reaches into shallow water; the path and the water set which
 * way it faces. `houseOf` then lays it, course by course, from the plot `plan` returns.
 */

/** What `plan` asks of the land. */
export interface Land {
  /** The ground at a column, the first air cell over it. */
  ground: (x: number, z: number) => number;
  /** The kind of the land's top at a column, where known. */
  surface: (x: number, z: number) => number | undefined;
  /** Whether a tree stands in a column. */
  tree: (x: number, z: number) => boolean;
}

/** What a town has to build with: logs for frames, cabins and shingles, stone for footings, walls and slate, reed for thatch. */
export interface Materials {
  logs: boolean;
  stone: boolean;
  reed: boolean;
}

/** Where a building goes: near its middle, its door towards a point, on some land, from what the town has, among its neighbours. */
export interface Site {
  x: number;
  z: number;
  toward: readonly [number, number];
  land: Land;
  /** What is on hand; all of it by default. */
  materials?: Partial<Materials>;
  /** The town's other plots, so a building never comes out its neighbour's twin. */
  neighbours?: readonly Plot[];
}

/** A style's roof pitches, its own first: thatch at 45 degrees or steeper, slate low or at 45, high ground broad or steep. */
const PITCHES: Record<Style, readonly number[]> = { meadow: [1, 1.5], woods: [1.5, 1], coast: [0.67, 1], dry: [0], high: [0.5, 1], snow: [1.5, 2] };

/** Whether the town can make a roof of a kind: thatch from reed, shingles from logs, slate and tile from stone, earth anywhere. */
const roofMade = (kind: number, have: Materials) => (kind === Kind.thatch ? have.reed : kind === Kind.shingle ? have.logs : kind === Kind.slate || kind === Kind.tile ? have.stone : true);

/**
 * The walls and roof a style comes to with what the town has: stone walls go to timber or logs
 * without stone, timber and logs to stone or earth without logs; the roof to the first of its own,
 * shingles, slate and thatch the town can make.
 */
function madeOf(style: Style, have: Materials): { walls: Walls; roof: number } {
  const look = STYLES[style];
  let walls = look.walls;
  if (!have.stone && (walls === 'stone' || walls === 'mixed')) walls = style === 'coast' || style === 'meadow' ? 'timber' : 'cabin';
  if (!have.logs && (walls === 'timber' || walls === 'cabin' || walls === 'mixed')) walls = have.stone ? 'stone' : 'adobe';
  const roof = look.flat ? Kind.adobe : ([look.roof, Kind.shingle, Kind.slate, Kind.thatch].find((kind) => roofMade(kind, have)) ?? Kind.adobe);
  return { walls, roof };
}

const wet = (land: Land, x: number, z: number) => land.ground(x, z) <= SEA;

/** The share of water in a ring of columns round a point. */
function waterShare(land: Land, x: number, z: number, reach: number) {
  let [water, all] = [0, 0];
  for (let dz = -reach; dz <= reach; dz += 4) {
    for (let dx = -reach; dx <= reach; dx += 4) {
      if (Math.hypot(dx, dz) > reach) continue;
      all++;
      if (wet(land, Math.round(x + dx), Math.round(z + dz))) water++;
    }
  }
  return water / all;
}

/** The nearest water along eight bearings within `reach`, or undefined. */
function waterNear(land: Land, x: number, z: number, reach: number) {
  for (let out = 2; out <= reach; out += 2) {
    for (let n = 0; n < 8; n++) {
      const [wx, wz] = [Math.round(x + Math.cos((n / 8) * Math.PI * 2) * out), Math.round(z + Math.sin((n / 8) * Math.PI * 2) * out)];
      if (wet(land, wx, wz)) return { x: wx, z: wz, away: out };
    }
  }
  return undefined;
}

/**
 * The style the land asks for at a point: snow near and over the snow line, high ground's over the
 * treeline or on bare rock, dry country's on red rock and sand away from water, the windy coast's
 * where open water lies round, the woods' among trees, and the meadow's elsewhere.
 */
export function styleAt(land: Land, x: number, z: number): Style {
  const [cx, cz] = [Math.round(x), Math.round(z)];
  const height = land.ground(cx, cz);
  const kind = land.surface(cx, cz);
  if (kind === Kind.snow || height > SNOW.line - 90) return 'snow';
  if (height > ALPINE.treeline - 60 || kind === Kind.stone) return 'high';
  if (kind === Kind.clay || kind === Kind.ash || (kind === Kind.sand && !waterNear(land, cx, cz, 16))) return 'dry';
  if (waterNear(land, cx, cz, 48) && waterShare(land, cx, cz, 200) > 0.3) return 'coast';
  let trees = 0;
  for (let dz = -40; dz <= 40; dz += 2) for (let dx = -40; dx <= 40; dx += 2) if (land.tree(cx + dx, cz + dz)) trees++;
  return trees >= 8 ? 'woods' : 'meadow';
}

/** Each land's styles by the point asked, so a town's buildings, which ask at its hearth, share one. */
const styles = new WeakMap<Land, Map<string, Style>>();
function styleOf(land: Land, x: number, z: number) {
  let known = styles.get(land);
  if (!known) styles.set(land, (known = new Map()));
  const key = `${Math.round(x)},${Math.round(z)}`;
  let style = known.get(key);
  if (!style) known.set(key, (style = styleAt(land, x, z)));
  return style;
}

/** A use's footprint, storeys and chimney for a style, by its research sketch. */
function sizeOf(use: Use, style: Style, random: () => number): { width: number; depth: number; storeys: 1 | 2 } {
  const between = (a: number, b: number) => a + Math.floor(random() * (b - a + 1));
  switch (use) {
    case 'cottage':
      if (style === 'woods') return { width: 5, depth: random() < 0.5 ? 7 : 9, storeys: 1 };
      if (style === 'coast') return { width: 5, depth: 8, storeys: 1 };
      if (style === 'dry') return { width: between(5, 7), depth: between(6, 8), storeys: random() < 0.45 ? 2 : 1 };
      if (style === 'high' || style === 'snow') return { width: 7, depth: between(7, 9), storeys: random() < 0.6 ? 2 : 1 };
      return { width: between(5, 6), depth: between(7, 8), storeys: 1 };
    case 'longhouse':
      return { width: 5, depth: between(9, 11), storeys: 1 };
    case 'hall':
      return { width: between(6, 7), depth: between(7, 9), storeys: 2 };
    case 'workroom':
      return { width: between(7, 8), depth: between(6, 8), storeys: 1 };
    case 'smithy':
      return { width: 5, depth: 6, storeys: 1 };
    case 'sawpit':
      return { width: 5, depth: 7, storeys: 1 };
    case 'boatshed':
      return { width: 5, depth: 7, storeys: 1 };
    case 'granary':
      return { width: 5, depth: 5, storeys: 1 };
    case 'stalls':
      return { width: 7, depth: 3, storeys: 1 };
    case 'shrine':
      return { width: 3, depth: 3, storeys: 1 };
    case 'well':
      return { width: 5, depth: 3, storeys: 1 };
    case 'mill':
      return { width: 5, depth: 5, storeys: 1 };
    case 'chapel':
      return { width: 7, depth: style === 'dry' ? 10 : 11, storeys: 1 };
  }
}

/** How far a building with no site at a place is moved, past any town's footprint. */
const UNSITED = 1 << 20;

/**
 * What would drive a mill at a point: a wheel where a stream, river or lake lies within 8 cells
 * (not the open sea, which makes a town coastal), sails where the ground stands 2 over its ring 20
 * out or the town is on high ground; else nothing.
 */
function millAt(land: Land, x: number, z: number, style: Style): 'wind' | 'water' | undefined {
  const [cx, cz] = [Math.round(x), Math.round(z)];
  if (style !== 'coast' && waterNear(land, cx, cz, 8)) return 'water';
  if (style === 'high' || style === 'snow') return 'wind';
  let ring = 0;
  for (let n = 0; n < 16; n++) ring += land.ground(Math.round(cx + Math.cos((n / 16) * Math.PI * 2) * 20), Math.round(cz + Math.sin((n / 16) * Math.PI * 2) * 20)) / 16;
  return land.ground(cx, cz) >= ring + 2 ? 'wind' : undefined;
}

/** The facing whose front looks from a plot's middle towards a point. */
const facingTo = (fx: number, fz: number, tx: number, tz: number) => {
  const [dx, dz] = [tx - fx, tz - fz];
  return (Math.abs(dx) > Math.abs(dz) ? (dx > 0 ? 1 : 3) : dz > 0 ? 2 : 0) as Plot['facing'];
};

/** A plot moved so its middle lies at a point. */
function centred(plot: Plot, x: number, z: number) {
  plot.x = 0;
  plot.z = 0;
  const [mx, mz] = middleOf(plot);
  plot.x = Math.round(x - mx);
  plot.z = Math.round(z - mz);
  return plot;
}

/** The lowest and highest ground under a plot, its water columns, and its front row's mean ground. */
function groundUnder(plot: Plot, land: Land) {
  let [low, high, water, front] = [Infinity, -Infinity, 0, 0];
  for (let v = 0; v < plot.depth; v++) {
    for (let u = 0; u < plot.width; u++) {
      const g = land.ground(...cellOf(plot, u, v));
      if (g <= SEA) water++;
      else [low, high] = [Math.min(low, g), Math.max(high, g)];
      if (v === 0) front += g / plot.width;
    }
  }
  return { low, high, water, front };
}

/**
 * Plans a building of a use near a site: its size from the use's sketch in the land's style, its
 * door towards the site's point (a boat shed's back to the water, a bank house's byre downhill),
 * and its base from the ground it stands on. Returns the plot `houseOf` lays and a town checks.
 */
export function plan(use: Use, site: Site, random: () => number): Plot {
  const { land } = site;
  const style = styleOf(land, site.toward[0], site.toward[1]);
  let { width, depth, storeys } = sizeOf(use, style, random);
  // A pitched house turns its long side to the path now and then, its ridge across the front
  let across = dwelt(use) && use !== 'workroom' && !STYLES[style].flat && random() < 0.4;
  if (across && depth > width) [width, depth] = [depth, width];
  let facing = facingTo(site.x, site.z, site.toward[0], site.toward[1]);
  // A mill where its power is: a wheel in a stream, river or lake close by, else sails on ground standing over its round
  const mill = use === 'mill' ? millAt(land, site.x, site.z, style) : undefined;
  if (mill === 'water') [width, depth] = [6, 7];
  // A boat shed and a water mill turn their backs to the nearest water
  const water = use === 'boatshed' || mill === 'water' ? waterNear(land, site.x, site.z, use === 'boatshed' ? 24 : 8) : undefined;
  if (water) facing = facingTo(water.x, water.z, site.x, site.z);
  // Now and then a house turns its gable to the slope rather than the path
  else if (dwelt(use) && random() < 0.2) facing = ((facing + (random() < 0.5 ? 1 : 3)) % 4) as Plot['facing'];
  const bodyWidth = use === 'workroom' ? width - 2 : width;
  const have: Materials = { logs: true, stone: true, reed: true, ...site.materials };
  const { walls, roof } = madeOf(style, have);
  // A pitch of the style's
  const pitches = PITCHES[style];
  let pitch = pitches[random() < 0.65 ? 0 : pitches.length - 1]!;
  const plot: Plot = {
    x: 0,
    z: 0,
    width,
    depth,
    facing,
    storeys,
    walls,
    door: 1 + Math.floor(random() * Math.max(1, bodyWidth - 2)),
    chimney: 1 + Math.floor(random() * Math.max(1, bodyWidth - 2)),
    use,
    style,
    roof,
    pitch,
    across,
    footing: have.stone ? Kind.cobble : Kind.plank,
    ...(mill ? { mill } : {}),
    ...(mill === 'water' ? { base: 'stilts' as const } : {}),
  };
  centred(plot, site.x, site.z);
  // A water mill steps back to the water's edge, so its wheel at the back dips in
  if (mill === 'water') {
    const [bx, bz] = [cellOf(plot, 0, 1)[0] - cellOf(plot, 0, 0)[0], cellOf(plot, 0, 1)[1] - cellOf(plot, 0, 0)[1]];
    for (let k = 0; k < 8 && !wet(land, ...cellOf(plot, plot.width, plot.depth - 1)); k++) Object.assign(plot, { x: plot.x + bx, z: plot.z + bz });
  }
  // A mill with no power where it would stand goes where no town builds, so the town looks on
  if (use === 'mill' && !mill) return Object.assign(plot, { x: plot.x + UNSITED, z: plot.z + UNSITED });
  // Never its nearest neighbour's twin: another pitch, else the ridge turned, else another height
  const [mx, mz] = middleOf(plot);
  const near = (site.neighbours ?? [])
    .map((other) => ({ other, away: Math.hypot(middleOf(other)[0] - mx, middleOf(other)[1] - mz) }))
    .filter(({ away }) => away < 22)
    .sort((a, b) => a.away - b.away)[0]?.other;
  if (near && !STYLES[style].flat && (near.pitch ?? 1) === pitch && (near.across === true) === across && near.storeys === storeys) {
    if (pitches.length > 1) pitch = pitches.find((other) => other !== pitch)!;
    else {
      // The ridge turned with the house, its long side under the ridge
      across = !across;
      if (across === plot.depth > plot.width) [plot.width, plot.depth] = [plot.depth, plot.width];
      plot.door = Math.min(plot.door, plot.width - 2);
      plot.chimney = Math.min(plot.chimney, plot.width - 2);
      centred(plot, site.x, site.z);
    }
    Object.assign(plot, { pitch, across });
  }
  if (!dwelt(use)) return plot;

  // On a steep bank, the front downhill over a byre storey cut into the slope
  let under = groundUnder(plot, land);
  if (under.high - under.low >= 3 && under.water === 0) {
    let best = facing;
    let lowest = Infinity;
    for (const turn of [0, 1, 2, 3] as const) {
      const turned = centred({ ...plot, facing: turn }, site.x, site.z);
      const { front } = groundUnder(turned, land);
      if (front < lowest) [lowest, best] = [front, turn];
    }
    centred(Object.assign(plot, { facing: best }), site.x, site.z);
    return Object.assign(plot, { base: 'bank' as Base, under: 3 });
  }
  // Reaching into shallow water, on stilts over it
  if (under.water > 0) return Object.assign(plot, { base: 'stilts' as Base, under: 3 });
  return plot;
}
