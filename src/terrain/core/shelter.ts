import { cameras } from '@typegpu/kit';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { glassy, Kind, leafy, STOREYS, VOLUME } from '../../world/cells.ts';
import { bottomOf, topOf } from '../../world/runs.ts';
import { HANDLES, MARGIN, SPAN, type Where } from './layout.ts';
import type { Maps } from './maps.ts';
import type { TerrainVolume } from './volume.ts';

/** The shelter field's texels: one to every second column, and to every fourth cell up. */
const SHELTER = VOLUME / 2;
const RISE = 4;
const LAYERS = STOREYS / RISE;
/**
 * Points this near the eye, by the largest of their three ways, read the field, easing to the
 * land's look over the last 8 cells: the volume's centre strays 12 cells from the eye, so the
 * field's texels there look 14 columns out without reaching its side, and read the same however
 * it moves.
 */
const SHELTERED = VOLUME / 2 - 12 - 14;
/** How much of the sky leaves overhead hide. */
const LEAVES = 0.5;
/** A run list's header holds its count of runs in its low 16 bits. */
const RUN_COUNT = 0xffff;

/** How far out, in columns, a point's air looks for what hides the sky, in eight directions. */
export const LOOKS = tgpu.const(d.arrayOf(d.f32, 4), [2, 4, 8, 14]);
/**
 * The sky one look `far` columns out hides from air at height `eye`, by the rock there: `cover`'s
 * highest top under the eye, its lowest bottom over it (1e4 for none) and its top. A top hides
 * the cosine-weighted sky under it, the square of its sine; a stretch over the eye, its band.
 */
export const hiddenBy = (cover: d.v3f, eye: number, far: number) => {
  'use gpu';
  const over = std.max(d.vec3f(cover.x, cover.z, cover.y) - eye, d.vec3f());
  const hidden = (over * over) / (over * over + far * far);
  return std.max(hidden.x, std.select(d.f32(0), hidden.y - hidden.z, cover.y < 1e4));
};
/** The sky rock `rise` over the eye hides one way, reaching `reach` columns out that way. */
export const overhead = (reach: number, rise: number) => {
  'use gpu';
  return (reach * reach) / (reach * reach + rise * rise);
};

/** What the shelter field reads: the terrain's uniform, the maps' run lists and the volume's cells and roofs. */
export interface ShelterInputs {
  readonly where: TgpuUniform<typeof Where>;
  readonly maps: Maps;
  readonly volume: TerrainVolume;
}

/**
 * The 4-channel 3D shelter & bounce-GI field over the volume (`rgba8unorm`):
 * - `x` (`open`): true sky visibility (0 deep in caves → 1 open sky)
 * - `y` (`canopy`): foliage canopy cover (0 open/rock → 1 deep forest)
 * - `z` (`bounce`): 1-bounce indirect daylight GI from cave mouths, archways, and sunlit canyon walls
 * - `w` (`enclosed`): fraction of directions sealed under solid rock (1 deep underground)
 */
export function create(root: TgpuRoot, { where, maps, volume }: ShelterInputs) {
  const { map } = maps;
  const { roof, voxelAt } = volume;
  const shelters = root
    .createTexture({ size: [SHELTER, SHELTER, LAYERS], dimension: '3d', format: 'rgba8unorm' })
    .$usage('storage', 'sampled');
  const sheltering = shelters.createView(d.textureStorage3d('rgba8unorm', 'write-only'));
  const sheltered = shelters.createView(d.texture3d(d.f32));
  const blend = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  const isAir = (p: d.v3i) => {
    'use gpu';
    if (p.x < 0 || p.x >= VOLUME || p.y < 0 || p.y >= STOREYS || p.z < 0 || p.z >= VOLUME) return false;
    const kind = voxelAt(p);
    return kind === Kind.air || kind === Kind.lamp || leafy(kind) || glassy(kind);
  };

  /**
   * The rock a volume column holds against a point of air at height `eye`: the highest top of the
   * stretches that start under the eye, the bottom of the lowest one over it, 1e4 for none, and
   * its roof. A column without stretches is solid to its roof, its trees too.
   */
  const coverAt = (at: d.v2i, eye: number) => {
    'use gpu';
    const listed = map.$[HANDLES + d.u32(at.y + MARGIN) * SPAN + d.u32(at.x + MARGIN)];
    const roofed = d.f32(roof.$[at.y * VOLUME + at.x].x);
    if (listed === 0) return d.vec3f(roofed, 1e4, roofed);
    let wall = d.f32(0);
    let lid = d.f32(1e4);
    const count = map.$[listed] & RUN_COUNT;
    for (let i = d.u32(1); i <= count; i++) {
      const run = map.$[listed + i];
      const bottom = d.f32(bottomOf(run));
      if (bottom < eye) wall = std.max(wall, d.f32(topOf(run)));
      else lid = std.min(lid, bottom);
    }
    return d.vec3f(std.select(wall, roofed, lid >= 1e4), lid, roofed);
  };

  /**
   * Fills the 4-channel shelter & indirect-bounce field from the volume's cells and column runs.
   * Texels inside solid rock search only locally (±3 cells vertically or ±1 horizontally) so
   * surfaces read their adjacent air without cave ceilings/walls ever leaking mountaintop sky.
   */
  const shelter = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [4, 4, 4],
      in: { id: d.builtin.globalInvocationId },
    })(({ id }) => {
      'use gpu';
      if (id.x >= SHELTER || id.y >= SHELTER || id.z >= LAYERS) return;
      let col = d.vec2i(id.xy * 2);
      let y = d.i32(id.z * RISE);
      let found = isAir(d.vec3i(col.x, y, col.y));
      // Solid texels only search locally. If rock continues immediately above (cave ceilings >= 2 blocks thick),
      // check cave air below first so mountaintop sky never leaks downward through a roof.
      if (!found && !isAir(d.vec3i(col.x, y + 1, col.y))) {
        for (let dy = d.i32(1); dy <= 3; dy++) {
          if (isAir(d.vec3i(col.x, y - dy, col.y))) {
            y -= dy;
            found = true;
            break;
          }
        }
      }
      if (!found) {
        for (let dy = d.i32(1); dy <= 3; dy++) {
          if (isAir(d.vec3i(col.x, y + dy, col.y))) {
            y += dy;
            found = true;
            break;
          }
        }
      }
      if (!found) {
        for (let dy = d.i32(1); dy <= 3; dy++) {
          if (isAir(d.vec3i(col.x, y - dy, col.y))) {
            y -= dy;
            found = true;
            break;
          }
        }
      }
      if (!found) {
        // Horizontal wall texel: prefer an adjacent roofed (indoor/cave) air cell over outdoor air
        // so 1-block-thick walls never bleed daylight indoors.
        const eye0 = d.f32(where.$.floor + y) + 0.5;
        let pick = d.vec2i(col);
        let pickedRoof = false;
        for (let d4 = 0; d4 < 4; d4++) {
          const dx = std.select(std.select(d.i32(0), d.i32(1), d4 === 1), d.i32(-1), d4 === 0);
          const dz = std.select(std.select(d.i32(0), d.i32(1), d4 === 3), d.i32(-1), d4 === 2);
          const nx = col.x + dx;
          const nz = col.y + dz;
          if (isAir(d.vec3i(nx, y, nz))) {
            const roofed = d.f32(roof.$[nz * VOLUME + nx].x) > eye0;
            if (!found || (roofed && !pickedRoof)) {
              pick = d.vec2i(nx, nz);
              pickedRoof = roofed;
              found = true;
            }
          }
        }
        col = d.vec2i(pick);
      }
      if (!found) {
        std.textureStore(sheltering.$, id, d.vec4f(0, 0, 0, 1));
        return;
      }

      const eye = d.f32(where.$.floor + y) + 0.5;
      const over = roof.$[col.y * VOLUME + col.x];
      const hung = d.f32(over.x) > eye;
      let open = d.f32(0);
      let canopy = d.f32(0);
      let bounce = d.f32(0);
      let sealedWays = d.f32(0);

      if (hung) {
        // Under solid rock or a built roof: find exact local ceiling height in voxels
        let ceilDy = d.f32(16);
        for (let dy = d.i32(1); dy <= 16; dy++) {
          if (y + dy >= STOREYS || !isAir(d.vec3i(col.x, y + dy, col.y))) {
            ceilDy = d.f32(dy);
            break;
          }
        }
        // Walk 8 horizontal voxel rays up to 16 cells: solid walls block immediately (zero X-ray leaks),
        // while unobstructed openings (cave mouths, skylights, windows, archways) admit true sky + 1-bounce GI
        for (let way = 0; way < 8; way++) {
          const angle = (d.f32(way) * Math.PI) / 4;
          const toward = d.vec2f(std.cos(angle), std.sin(angle));
          let exitFar = d.f32(0);
          let extRock = d.f32(0);
          let extLeaves = d.f32(0);
          for (let step = d.i32(1); step <= 16; step++) {
            const far = d.f32(step);
            const at = std.clamp(col + d.vec2i(std.round(toward * far)), d.vec2i(), d.vec2i(VOLUME - 1));
            const passable =
              isAir(d.vec3i(at.x, y, at.y)) ||
              isAir(d.vec3i(at.x, std.max(y - 1, 0), at.y)) ||
              isAir(d.vec3i(at.x, std.min(y + 1, STOREYS - 1), at.y)) ||
              (ceilDy > 2.5 && isAir(d.vec3i(at.x, std.min(y + 2, STOREYS - 1), at.y)));
            if (!passable) break;
            const colOver = roof.$[at.y * VOLUME + at.x];
            if (d.f32(colOver.x) <= eye + 1.5) {
              exitFar = far;
              const crown = std.max(d.f32(colOver.y) - eye, 0);
              extLeaves = (crown * crown) / (crown * crown + far * far);
              const outFar = far + 4;
              const outAt = std.clamp(col + d.vec2i(std.round(toward * outFar)), d.vec2i(), d.vec2i(VOLUME - 1));
              extRock = hiddenBy(coverAt(outAt, eye), eye, outFar);
              const outCrown = std.max(d.f32(roof.$[outAt.y * VOLUME + outAt.x].y) - eye, 0);
              extLeaves = std.max(extLeaves, (outCrown * outCrown) / (outCrown * outCrown + outFar * outFar));
              break;
            }
          }
          if (exitFar > 0) {
            const reachFade = 1 - std.smoothstep(9, 16, exitFar);
            const rock = std.max(overhead(exitFar, std.max(ceilDy, 1.85)) * 0.68, extRock);
            open += (1 - rock) * (1 - LEAVES * extLeaves) * reachFade;
            bounce += (1 / (1 + exitFar * 0.28)) * (1 - extRock * 0.68) * (1 - extLeaves * 0.45) * reachFade;
          } else {
            sealedWays += 1;
          }
        }
        open = std.pow(std.saturate(open / 3.0), 0.66);
        bounce = std.saturate(bounce / 2.6);
      } else {
        // Open sky overhead: fast 4-step horizon & foliage canopy occlusion + sunlit cliff bounce GI
        for (let way = 0; way < 8; way++) {
          const angle = (d.f32(way) * Math.PI) / 4;
          const toward = d.vec2f(std.cos(angle), std.sin(angle));
          let rock = d.f32(0);
          let leaves = d.f32(0);
          let cliffBounce = d.f32(0);
          for (let step = 0; step < 4; step++) {
            const far = LOOKS.$[step];
            const at = std.clamp(col + d.vec2i(std.round(toward * far)), d.vec2i(), d.vec2i(VOLUME - 1));
            const cover = coverAt(at, eye);
            const hid = hiddenBy(cover, eye, far);
            rock = std.max(rock, hid);
            const crown = std.max(d.f32(roof.$[at.y * VOLUME + at.x].y) - eye, 0);
            leaves = std.max(leaves, (crown * crown) / (crown * crown + far * far));
            if (cover.y >= 1e4 && cover.x > eye + 2.0) {
              cliffBounce = std.max(cliffBounce, hid * (1 / (1 + far * 0.14)));
            }
          }
          open += (1 - rock) * (1 - LEAVES * leaves);
          canopy += leaves;
          bounce += cliffBounce * 0.45;
        }
        open /= 8;
        canopy /= 8;
        bounce = std.saturate(bounce / 4.2);
        if (d.f32(over.y) > std.max(eye, d.f32(over.x))) {
          open *= 1 - LEAVES;
          canopy = std.max(canopy, 0.72);
        }
      }
      const shaftEnclosed = std.smoothstep(0.8, 0.95, 1 - open) * (1 - canopy);
      const enclosed = std.select(shaftEnclosed, std.saturate(sealedWays / 8 + std.select(d.f32(0), d.f32(0.15), sealedWays >= 6)), hung);
      std.textureStore(sheltering.$, id, d.vec4f(open, canopy, bounce, enclosed));
    }),
  });

  /** How much a point reads the shelter field rather than its own sky, from 1 near the eye to 0. */
  const fieldIn = (point: d.v3f) => {
    'use gpu';
    const off = std.abs(point - cameras.current.$.position);
    return std.saturate((SHELTERED - std.max(std.max(off.x, off.y), off.z)) / 8);
  };

  /** Full 4-channel shelter info `(open, canopy, bounce, enclosed)` at `point`, easing to open outside. */
  const shelterInfoAt = (point: d.v3f, outside: number) => {
    'use gpu';
    const fallback = d.vec4f(outside, 0, 0, 0);
    const inside = fieldIn(point);
    if (inside <= 0) return fallback;
    const local = point.xz - d.vec2f(where.$.levels[0].xy + MARGIN);
    // A texel stands for the cell at its corner, the first of its two columns and four cells up
    const texel = (d.vec3f(local.x, local.y, point.y - d.f32(where.$.floor)) - 0.5) / d.vec3f(2, 2, RISE);
    const uvw = (texel + 0.5) / d.vec3f(SHELTER, SHELTER, LAYERS);
    return std.mix(fallback, std.textureSampleLevel(sheltered.$, blend.$, uvw, 0), inside);
  };

  /** How much of the sky a point near the eye sees, from 0 to 1, easing to `outside` further out. */
  const shelterAt = (point: d.v3f, outside: number) => {
    'use gpu';
    return shelterInfoAt(point, outside).x;
  };

  return {
    shelters,
    shelter,
    fieldIn,
    shelterAt,
    shelterInfoAt,

    /** Fills the shelter field from the volume's cells and roofs. */
    fill(pass: TgpuComputePass) {
      shelter.with(pass).dispatchWorkgroups(SHELTER / 4, SHELTER / 4, LAYERS / 4);
    },
  };
}
