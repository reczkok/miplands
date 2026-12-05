import { d, std, tgpu } from 'typegpu';
import { DRY_MASK, DRY_SHIFT, HEIGHT_MASK, Kind, KIND_MASK, KIND_SHIFT, leafPlaceOf, leafy, SEA, TREE_SHIFT, turfy } from '../cells.ts';
import * as perlin from '../perlin.ts';
import { Burn, BURNT, burntOf, heatOf, leeOf } from './burns.ts';
import { Ground, groundAt } from './geography.ts';
import { GROVE, GROVE_SHIFT } from './groves.ts';
import { FLOOR, groundColorOf, packLookColor } from './materials.ts';
import { SEED } from './relief.ts';
import { treeColorOf } from './stands.ts';
import {
  densityOf,
  farTopOf,
  GIANT_TALL,
  Grove,
  groveOf,
  OAK_REACHES,
  OAK_TALL,
  PALM_TALL,
  reachOf,
  roomOf,
  SMALL_GIANT_REACH,
  SMALL_GIANT_TALL,
  SPIRE_TALL,
  SPIRE_ZONE,
  worldTreeOf,
  zoned,
} from './trees.ts';

/**
 * A level's cell packed: `columnAt` puts the ground, its grove's tree, a blast's burn and the still
 * water together into a column, a look and a still top, which the packed column's readers unpack.
 */

/** The share of a grove's ground its tree's crown covers, about. */
const CROWN = 0.6;

/**
 * A map cell: its packed column, the first word of its look, and the top of the still water the
 * land holds over it, as `stillOf` reads it: the sea's, a pond's, or 0 for none.
 */
export const Cell = d.struct({ column: d.u32, look: d.u32, still: d.u32 });

/**
 * The column of a level's cell, `spacing` columns wide from `cell`, packed: its height, surface
 * kind, dryness and tree; and its look's colour. Up to a grove's spacing a cell holds the tree
 * whose trunk stands in it; a wider cell rises to the crowns as often as crowns cover the ground
 * under it, and takes their colour. `blast` is where the cell lies in the nearest big blast's
 * footprint, as `burntOf` takes it: in its bands the ground burns to ash, under bare trunks, or
 * browns under thinned, turned crowns.
 */
export const columnAt = tgpu.fn([d.vec2i, d.i32, d.vec4f], Cell)((cell, spacing, blast) => {
  'use gpu';
  const centre = d.vec2f(cell) + d.f32(spacing) * 0.5;
  // The ground at the cell, the land 8 cells on from a blast's burst where its lee shows, and where
  // a coarser cell holds a grove's trunk the ground under the trunk, from one call of the ground:
  // compilers inline each call
  let ground = Ground();
  let under = Ground();
  let burn = Burn();
  let burnt = d.f32(0);
  let grove = Grove();
  let offset = d.vec2u();
  let trunked = false;
  for (let n = 0; n < 3; n++) {
    if (n === 1 && !burn.lee) continue;
    if (n === 2 && !trunked) break;
    const at = std.select(std.select(centre, centre + blast.yz * 8, n === 1), d.vec2f(grove.trunk) + 0.5, n === 2);
    const found = groundAt(at, std.select(d.f32(spacing), d.f32(1), n === 2));
    if (n === 0) {
      ground = Ground(found);
      under = Ground(found);
      burn = burntOf(blast, centre, d.f32(spacing));
      burnt = burn.reach;
      grove = groveOf(std.bitShiftRight(cell + std.intdiv(spacing, 2), GROVE_SHIFT));
      offset = d.vec2u(grove.trunk - cell);
      // A grove's cell holds a trunk anywhere in it in steps of two, so two bits still hold it
      if (spacing === GROVE) offset = d.vec2u(std.bitShiftRight(grove.trunk - cell - 1, d.vec2u(1)));
      trunked = !(spacing === 1 || spacing > GROVE || ground.pond !== 0 || !std.all(std.lt(offset, d.vec2u(d.u32(std.min(spacing, 4))))));
    } else if (n === 1) burnt = leeOf(burn, ground.height, found.height);
    else under = Ground(found);
  }
  // How hot it burnt, from 1 at the charred ground out to 0 past the fringe; in the fringe how
  // many trees stand, and how many of those burnt bare, the rest turned
  const scorch = std.smoothstep(1, BURNT.charred, burnt);
  const fringe = burnt >= BURNT.charred && burnt < 1;
  const standing = std.select(d.f32(1), 1 - 0.5 * scorch, fringe);
  const barren = std.select(d.f32(0), std.mix(0.65, 0.95, scorch), fringe);
  let height = d.u32(ground.height);
  let kind = ground.kind;
  let tree = d.u32(0);
  const still = stillOver(ground);
  // A coarse cell's crowns rise over it, a grove's cell holds its trunk's tree. A coarse cell holds
  // no trunk, so `under` is its own ground, and both ask the grove's tree from one call each
  const coarse = spacing > GROVE;
  const holds = ground.pond === 0 && std.all(std.lt(offset, d.vec2u(d.u32(std.min(spacing, 4)))));
  let world = d.i32(-1);
  if (coarse || holds) world = worldTreeOf(grove.trunk, grove.roll, under);
  const recipe = world === PALM_TALL || world === GIANT_TALL;
  // At spacing 1 the admitted offset is zero, so the cell is the trunk's column, and `under` its ground
  const growing = densityOf(under.forest, std.select(d.vec2f(grove.trunk), centre, coarse)) * standing;
  let grows = false;
  // A coarse cell's crowns rise only over land at the sea or above, so `shapeAt` tells the sea as this does
  if (coarse) grows = burnt >= BURNT.charred && world >= 0 && ground.height >= SEA && (((turfy(kind) || kind === Kind.basalt) && grove.roll < growing * CROWN * (1 - barren)) || recipe);
  else if (holds) grows = burnt >= BURNT.bare && world >= 0 && (((turfy(under.kind) || under.kind === Kind.basalt) && grove.roll < growing) || recipe);
  let zone = Grove();
  if (grows) zone = zoned(grove, under.height, under.forest);
  if (coarse) {
    if (grows) {
      height += d.u32(farTopOf(zone, world));
      kind = std.select(std.select(zone.leaf, d.u32(Kind.frond), world === PALM_TALL), d.u32(Kind.rust), fringe);
    }
  } else if (grows) {
    let tall = zone.tall;
    let crown = zone.leaf;
    // A recipe tree's kind rides in a broadleaf's height
    if (world === PALM_TALL || world === GIANT_TALL) {
      tall = d.u32(world);
      crown = Kind.leaf;
    } else if (world === SMALL_GIANT_TALL && crown === Kind.leaf) tall = SMALL_GIANT_TALL;
    else if (zone.tall === SPIRE_ZONE) tall = SPIRE_TALL;
    else if (crown === Kind.leaf || crown === Kind.rust) tall = OAK_TALL + std.select(std.select(d.u32(2), d.u32(1), tall <= 7), d.u32(0), tall <= 5);
    // A tree takes the room the groves before it leave: an oak grows smaller to fit, any other
    // gives way where it does not
    let fits = true;
    if (world !== PALM_TALL && world !== GIANT_TALL) {
      const oak = world !== SMALL_GIANT_TALL && tall !== SPIRE_TALL && (crown === Kind.leaf || crown === Kind.rust);
      const room = roomOf(grove, under, standing, std.select(reachOf(zone, under), d.f32(SMALL_GIANT_REACH), oak));
      if (oak) {
        while (tall > OAK_TALL && OAK_REACHES.$[tall - OAK_TALL] > room) tall -= 1;
        // An oak with no room for its smallest crown stands as one of the canopy's small trees
        if (OAK_REACHES.$[tall - OAK_TALL] > room) tall = SMALL_GIANT_TALL;
      }
      fits = room > 0;
    }
    const rise = d.u32(std.clamp(d.i32(under.height) - d.i32(height), -8, 7)) & 0xf;
    const turned = std.select(crown, d.u32(Kind.rust), fringe);
    const leaf = leafPlaceOf(turned);
    if (fits) tree = (tall - 3) | (leaf << 3) | (offset.x << 5) | (offset.y << 7) | (rise << 9);
    // A tree whose crown burnt off stands bare on the ash at its foot
    if (fits && grove.roll < growing * barren) kind = Kind.ash;
  }
  const crowned = leafy(kind);
  if (ground.pond === 0 && burnt < BURNT.charred) kind = Kind.ash;
  // The fringe's turf dries, and burns off to soil but for patches, fewer nearer in
  else if (ground.pond === 0 && fringe && turfy(kind) && perlin.sample((centre + SEED) / 9 + 6.3) * 0.5 + 0.5 < 0.15 + scorch * 0.75) kind = Kind.soil;
  const dry = std.max(ground.dry, scorch);
  // The far land paints woods wherever the canopy reaches, so the woods fray out into the fringe
  // and the burnt land has none, its crowns standing alone; on ash the canopy is the share its
  // bare trunks stand over, which darken it from afar as they would; so on the fringe's soil
  let canopy = std.select(densityOf(ground.forest, centre) * CROWN, d.f32(1), crowned) * std.smoothstep(0.7, 1.1, burnt);
  if ((kind === Kind.ash || kind === Kind.soil) && burnt >= BURNT.bare && burnt < 1) canopy = densityOf(ground.forest, centre) * standing;
  // Turf darkens in a wood's shade less, its litter and moss carrying the dark; a coarse cell takes
  // each in the share it covers. Each colour from one call of the palette: compilers inline each call
  const floored = kind === Kind.grass || kind === Kind.podzol || kind === Kind.moss;
  let color = d.vec3f();
  let turf = d.vec3f();
  let litter = d.vec3f();
  for (let n = std.select(0, 1, floored); n < std.select(1, 4, floored); n++) {
    const painted = std.select(std.select(std.select(d.u32(Kind.moss), d.u32(Kind.podzol), n === 2), d.u32(Kind.grass), n === 1), kind, n === 0);
    const paint = groundColorOf(painted, dry, ground.forest, ground.height, centre, d.f32(spacing));
    if (n === 0) color = d.vec3f(paint);
    else if (n === 1) turf = std.mix(paint, FLOOR, std.saturate(ground.forest * 1.6) * 0.45);
    else if (n === 2) litter = d.vec3f(paint);
    else color = std.mix(turf, std.mix(litter, paint, ground.floor.y), ground.floor.x);
  }
  // A far wood keeps its stand's colour, toned as its trees are, over a floor dark as their shade
  if (leafy(kind)) color = treeColorOf(kind, d.vec2f(std.bitShiftRight(grove.trunk, d.vec2u(GROVE_SHIFT))));
  else if (kind === Kind.soil) color = std.mix(color, FLOOR, std.saturate(ground.forest * 1.6) * 0.75);
  if (burnt < 1.1 && !crowned && ground.pond === 0) color = heatOf(burnt, color);
  return Cell({
    column: height | (kind << KIND_SHIFT) | (d.u32(dry * DRY_MASK + 0.5) << DRY_SHIFT) | (tree << TREE_SHIFT),
    look: packLookColor(color, canopy),
    still,
  });
});

/** The still water's word over the ground `ground`: a pond over its bed, the sea over land under its surface, or 0. */
const stillOver = (ground: d.Infer<typeof Ground>) => {
  'use gpu';
  return std.select(std.select(d.u32(0), d.u32(SEA), ground.height < SEA), d.u32(ground.height) + d.u32(ground.pond), ground.pond > 0);
};

/**
 * Of a level's cell as `columnAt` packs it, `spacing` columns wide from `cell`: its column with its
 * height alone, which a coarse cell's crowns raise only over land at the sea or above, and its
 * still water. Whether the cell is the generator's sea, as `seaColumn` tells it, reads the same of
 * both, from one call of the ground and none of the trees, burns or colours.
 */
export const shapeAt = tgpu.fn([d.vec2i, d.i32], d.vec2u)((cell, spacing) => {
  'use gpu';
  const ground = groundAt(d.vec2f(cell) + d.f32(spacing) * 0.5, d.f32(spacing));
  return d.vec2u(d.u32(ground.height), stillOver(ground));
});

/** The height of a packed column's top surface. */
export const heightOf = tgpu.fn([d.u32], d.i32)((column) => {
  'use gpu';
  return d.i32(column & HEIGHT_MASK);
});

/** The kind of a packed column's top cell. */
export const kindOf = tgpu.fn([d.u32], d.u32)((column) => {
  'use gpu';
  return (column >>> KIND_SHIFT) & KIND_MASK;
});

/** How dry a packed column's grass is, from 0 to 1. */
export const dryOf = tgpu.fn([d.u32], d.f32)((column) => {
  'use gpu';
  return d.f32((column >>> DRY_SHIFT) & DRY_MASK) / DRY_MASK;
});
