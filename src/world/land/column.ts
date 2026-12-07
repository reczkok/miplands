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

/** Approximate fraction of grove ground covered by its crown */
const CROWN = 0.6;

/** still encodes the sea or pond surface. Zero means dry */
export const Cell = d.struct({ column: d.u32, look: d.u32, still: d.u32 });

const stillOver = (ground: d.Infer<typeof Ground>) => {
  'use gpu';
  return std.select(std.select(d.u32(0), SEA, ground.height < SEA), d.u32(ground.height) + d.u32(ground.pond), ground.pond > 0);
};

/** Fine cells encode individual trunks. Cells wider than a grove sample crown coverage instead */
export const columnAt = tgpu.fn(
  [d.vec2i, d.i32, d.vec4f],
  Cell,
)((cell, spacing, blast) => {
  'use gpu';
  const centre = d.vec2f(cell) + d.f32(spacing) * 0.5;
  // Share one groundAt call site across the centre, blast lee and trunk samples. Shader compilers inline it
  let ground = Ground();
  let under = Ground();
  let burn = Burn();
  let burnt = d.f32(0);
  let grove = Grove();
  let offset = d.vec2u();
  /** Whether the grove's trunk falls in this dry cell */
  let holds = false;
  let trunked = false;

  for (let n = 0; n < 3; n++) {
    if (n === 1 && !burn.lee) continue;
    if (n === 2 && !trunked) break;
    const at = std.select(std.select(centre, centre + blast.yz * 8, n === 1), d.vec2f(grove.trunk) + 0.5, n === 2);
    const found = groundAt(at, std.select(d.f32(spacing), 1, n === 2));
    if (n === 0) {
      ground = Ground(found);
      under = Ground(found);
      burn = burntOf(blast, centre, d.f32(spacing));
      burnt = burn.reach;
      grove = groveOf(std.bitShiftRight(cell + std.intdiv(spacing, 2), GROVE_SHIFT));
      offset = d.vec2u(grove.trunk - cell);
      // Two-cell steps fit a grove's trunk offset into two bits
      if (spacing === GROVE) offset = d.vec2u(std.bitShiftRight(grove.trunk - cell - 1, d.vec2u(1)));
      holds = ground.pond === 0 && std.all(std.lt(offset, d.vec2u(std.min(spacing, 4))));
      trunked = holds && spacing !== 1 && spacing <= GROVE;
    } else if (n === 1) burnt = leeOf(burn, ground.height, found.height);
    else under = Ground(found);
  }

  const scorch = std.smoothstep(1, BURNT.charred, burnt);
  const fringe = burnt >= BURNT.charred && burnt < 1;
  const standing = std.select(1, 1 - 0.5 * scorch, fringe);
  const barren = std.select(0, std.mix(0.65, 0.95, scorch), fringe);
  let height = d.u32(ground.height);
  let kind = ground.kind;
  let tree = d.u32(0);
  const still = stillOver(ground);

  // Coarse cells sample the crown using their own ground. Finer cells use the ground under the trunk
  const coarse = spacing > GROVE;
  let world = d.i32(-1);
  if (coarse || holds) world = worldTreeOf(grove.trunk, grove.roll, under);
  const recipe = world === PALM_TALL || world === GIANT_TALL;
  // At spacing 1, admitting only offset zero makes the cell itself the trunk column
  const growing = densityOf(under.forest, std.select(d.vec2f(grove.trunk), centre, coarse)) * standing;
  let grows = false;
  // Keep crowns off submerged ground so height-only samples still identify the sea
  if (coarse)
    grows =
      burnt >= BURNT.charred &&
      world >= 0 &&
      ground.height >= SEA &&
      (((turfy(kind) || kind === Kind.basalt) && grove.roll < growing * CROWN * (1 - barren)) || recipe);
  else if (holds)
    grows = burnt >= BURNT.bare && world >= 0 && (((turfy(under.kind) || under.kind === Kind.basalt) && grove.roll < growing) || recipe);
  let zone = Grove();
  if (grows) zone = zoned(grove, under.height, under.forest);
  if (coarse) {
    if (grows) {
      height += d.u32(farTopOf(zone, world));
      kind = std.select(std.select(zone.leaf, Kind.frond, world === PALM_TALL), Kind.rust, fringe);
    }
  } else if (grows) {
    let tall = zone.tall;
    let crown = zone.leaf;
    // For recipe trees, the packed broadleaf height identifies the template family
    if (world === PALM_TALL || world === GIANT_TALL) {
      tall = d.u32(world);
      crown = Kind.leaf;
    } else if (world === SMALL_GIANT_TALL && crown === Kind.leaf) tall = SMALL_GIANT_TALL;
    else if (zone.tall === SPIRE_ZONE) tall = SPIRE_TALL;
    else if (crown === Kind.leaf || crown === Kind.rust) tall = OAK_TALL + std.select(std.select(d.u32(2), 1, tall <= 7), 0, tall <= 5);
    let fits = true;
    if (world !== PALM_TALL && world !== GIANT_TALL) {
      const oak = world !== SMALL_GIANT_TALL && tall !== SPIRE_TALL && (crown === Kind.leaf || crown === Kind.rust);
      const room = roomOf(grove, under, standing, std.select(reachOf(zone, under), SMALL_GIANT_REACH, oak));
      if (oak) {
        while (tall > OAK_TALL && OAK_REACHES.$[tall - OAK_TALL] > room) tall -= 1;
        if (OAK_REACHES.$[tall - OAK_TALL] > room) tall = SMALL_GIANT_TALL;
      }
      fits = room > 0;
    }
    const rise = d.u32(std.clamp(d.i32(under.height) - d.i32(height), -8, 7)) & 0xf;
    const turned = std.select(crown, Kind.rust, fringe);
    const leaf = leafPlaceOf(turned);
    if (fits) tree = (tall - 3) | (leaf << 3) | (offset.x << 5) | (offset.y << 7) | (rise << 9);
    if (fits && grove.roll < growing * barren) kind = Kind.ash;
  }
  const crowned = leafy(kind);
  if (ground.pond === 0 && burnt < BURNT.charred) kind = Kind.ash;
  else if (ground.pond === 0 && fringe && turfy(kind) && perlin.sample((centre + SEED) / 9 + 6.3) * 0.5 + 0.5 < 0.15 + scorch * 0.75)
    kind = Kind.soil;
  const dry = std.max(ground.dry, scorch);

  // Thin the painted canopy through the burn fringe with the surviving trees
  let canopy = std.select(densityOf(ground.forest, centre) * CROWN, 1, crowned) * std.smoothstep(0.7, 1.1, burnt);
  if ((kind === Kind.ash || kind === Kind.soil) && burnt >= BURNT.bare && burnt < 1) canopy = densityOf(ground.forest, centre) * standing;
  // At coarse spacing blend the cover colours within the cell footprint
  const floored = kind === Kind.grass || kind === Kind.podzol || kind === Kind.moss;
  let color = d.vec3f();
  let turf = d.vec3f();
  let litter = d.vec3f();
  for (let n = std.select(0, 1, floored); n < std.select(1, 4, floored); n++) {
    const painted = std.select(std.select(std.select(d.u32(Kind.moss), Kind.podzol, n === 2), Kind.grass, n === 1), kind, n === 0);
    const paint = groundColorOf(painted, dry, ground.forest, ground.height, centre, d.f32(spacing));
    if (n === 0) color = d.vec3f(paint);
    else if (n === 1) turf = std.mix(paint, FLOOR, std.saturate(ground.forest * 1.6) * 0.45);
    else if (n === 2) litter = d.vec3f(paint);
    else color = std.mix(turf, std.mix(litter, paint, ground.floor.y), ground.floor.x);
  }
  if (leafy(kind)) color = treeColorOf(kind, d.vec2f(std.bitShiftRight(grove.trunk, d.vec2u(GROVE_SHIFT))));
  else if (kind === Kind.soil) color = std.mix(color, FLOOR, std.saturate(ground.forest * 1.6) * 0.75);
  if (burnt < 1.1 && !crowned && ground.pond === 0) color = heatOf(burnt, color);
  return Cell({
    column: height | (kind << KIND_SHIFT) | (d.u32(dry * DRY_MASK + 0.5) << DRY_SHIFT) | (tree << TREE_SHIFT),
    look: packLookColor(color, canopy),
    still,
  });
});

/** Height and still water only. Sample the same ground as columnAt without evaluating its trees or colour */
export const shapeAt = tgpu.fn(
  [d.vec2i, d.i32],
  d.vec2u,
)((cell, spacing) => {
  'use gpu';
  const ground = groundAt(d.vec2f(cell) + d.f32(spacing) * 0.5, d.f32(spacing));
  return d.vec2u(ground.height, stillOver(ground));
});

export const heightOf = tgpu.fn(
  [d.u32],
  d.i32,
)((column) => {
  'use gpu';
  return d.i32(column & HEIGHT_MASK);
});

export const kindOf = tgpu.fn(
  [d.u32],
  d.u32,
)((column) => {
  'use gpu';
  return (column >>> KIND_SHIFT) & KIND_MASK;
});

export const dryOf = tgpu.fn(
  [d.u32],
  d.f32,
)((column) => {
  'use gpu';
  return d.f32((column >>> DRY_SHIFT) & DRY_MASK) / DRY_MASK;
});
