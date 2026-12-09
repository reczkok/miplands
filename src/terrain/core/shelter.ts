import { cameras } from '@typegpu/kit';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { glassy, Kind, leafy, STOREYS, VOLUME } from '../../world/cells.ts';
import { bottomOf, topOf } from '../../world/runs.ts';
import { HANDLES, MARGIN, SPAN, type Where } from './layout.ts';
import type { Maps } from './maps.ts';
import type { TerrainVolume } from './volume.ts';

/** One texel per two columns and per four cells up */
export const SHELTER = VOLUME / 2;
export const RISE = 4;
export const LAYERS = STOREYS / RISE;
/**
 * Chebyshev distance from the eye inside which points read the field, easing out over the last 8
 * cells. The volume centre strays up to 12 cells from the eye and texels look 14 columns out, so
 * reads stay inside the volume however it moves
 */
const SHELTERED = VOLUME / 2 - 12 - 14;
/** Sky share hidden by leaves overhead */
const LEAVES = 0.5;
/** Run count in the low 16 bits of a run list header */
const RUN_COUNT = 0xffff;

/** Horizon probe distances in columns, sampled in eight directions */
export const LOOKS = tgpu.const(d.arrayOf(d.f32, 4), [2, 4, 8, 14]);
const DIAGONAL = Math.SQRT1_2;
/** Eight ways round from +x, an eighth turn apart */
const COMPASS = tgpu.const(d.arrayOf(d.vec2f, 8), [
  d.vec2f(1, 0),
  d.vec2f(DIAGONAL, DIAGONAL),
  d.vec2f(0, 1),
  d.vec2f(-DIAGONAL, DIAGONAL),
  d.vec2f(-1, 0),
  d.vec2f(-DIAGONAL, -DIAGONAL),
  d.vec2f(0, -1),
  d.vec2f(DIAGONAL, -DIAGONAL),
]);
/** Column neighbours: -x, +x, -z, +z */
const SIDES = tgpu.const(d.arrayOf(d.vec2i, 4), [d.vec2i(-1, 0), d.vec2i(1, 0), d.vec2i(0, -1), d.vec2i(0, 1)]);
/**
 * Cosine-weighted sky hidden by one probe `far` columns out. `cover` is (highest top below the eye,
 * lowest bottom above it or 1e4, roof). A wall hides sin² of its elevation, an overhang its band
 */
export const hiddenBy = (cover: d.v3f, eye: number, far: number) => {
  'use gpu';
  const over = std.max(cover.xzy - eye, d.vec3f());
  const hidden = (over * over) / (over * over + far * far);
  return std.max(hidden.x, std.select(0, hidden.y - hidden.z, cover.y < 1e4));
};
/** Sky hidden in one direction by a ceiling `rise` above the eye extending `reach` columns */
export const overhead = (reach: number, rise: number) => {
  'use gpu';
  return (reach * reach) / (reach * reach + rise * rise);
};

export interface ShelterInputs {
  readonly where: TgpuUniform<typeof Where>;
  readonly maps: Maps;
  readonly volume: TerrainVolume;
}

/**
 * 3D `rgba8unorm` field over the volume: `x` sky visibility, `y` canopy cover, `z` single-bounce
 * daylight, `w` rock enclosure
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
   * `(highest top below the eye, lowest bottom above it or 1e4, roof)` from the column's runs.
   * Columns without runs are solid up to the roof, trees included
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
   * Solid texels search only locally (±3 cells vertically, ±1 horizontally) for adjacent air, so
   * cave ceilings and walls never leak mountaintop sky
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
      // With rock overhead, check below first so surface sky cannot leak through a roof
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
        // Prefer roofed neighbours so 1-block walls do not pull outdoor sky indoors
        const eye0 = d.f32(where.$.floor + y) + 0.5;
        let pick = d.vec2i(col);
        let pickedRoof = false;
        for (let side = 0; side < 4; side++) {
          const next = col + SIDES.$[side];
          if (isAir(d.vec3i(next.x, y, next.y))) {
            const roofed = d.f32(roof.$[next.y * VOLUME + next.x].x) > eye0;
            if (!found || (roofed && !pickedRoof)) {
              pick = d.vec2i(next);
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
        // Under a roof: find the local ceiling height
        let ceilDy = d.f32(16);
        for (let dy = d.i32(1); dy <= 16; dy++) {
          if (y + dy >= STOREYS || !isAir(d.vec3i(col.x, y + dy, col.y))) {
            ceilDy = d.f32(dy);
            break;
          }
        }
        // March 8 horizontal rays up to 16 cells. Solid stops a ray, openings to sky admit light and bounce
        for (let way = 0; way < 8; way++) {
          const toward = COMPASS.$[way];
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
              extLeaves = overhead(crown, far);
              const outFar = far + 4;
              const outAt = std.clamp(col + d.vec2i(std.round(toward * outFar)), d.vec2i(), d.vec2i(VOLUME - 1));
              extRock = hiddenBy(coverAt(outAt, eye), eye, outFar);
              const outCrown = std.max(d.f32(roof.$[outAt.y * VOLUME + outAt.x].y) - eye, 0);
              extLeaves = std.max(extLeaves, overhead(outCrown, outFar));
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
        // Open sky: 4-probe horizon and canopy occlusion plus sunlit cliff bounce
        for (let way = 0; way < 8; way++) {
          const toward = COMPASS.$[way];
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
            leaves = std.max(leaves, overhead(crown, far));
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
      const enclosed = std.select(shaftEnclosed, std.saturate(sealedWays / 8 + std.select(0, 0.15, sealedWays >= 6)), hung);
      std.textureStore(sheltering.$, id, d.vec4f(open, canopy, bounce, enclosed));
    }),
  });

  /** Field weight: 1 near the eye, 0 outside `SHELTERED` */
  const fieldIn = (point: d.v3f) => {
    'use gpu';
    const off = std.abs(point - cameras.current.$.position);
    return std.saturate((SHELTERED - std.max(std.max(off.x, off.y), off.z)) / 8);
  };

  /** `(open, canopy, bounce, enclosed)`, easing to `(outside, 0, 0, 0)` away from the eye */
  const shelterInfoAt = (point: d.v3f, outside: number) => {
    'use gpu';
    const fallback = d.vec4f(outside, 0, 0, 0);
    const inside = fieldIn(point);
    if (inside <= 0) return fallback;
    const local = point.xz - d.vec2f(where.$.levels[0].xy + MARGIN);
    // Texels sample the cell at their low corner
    const texel = (d.vec3f(local, point.y - d.f32(where.$.floor)) - 0.5) / d.vec3f(2, 2, RISE);
    const uvw = (texel + 0.5) / d.vec3f(SHELTER, SHELTER, LAYERS);
    return std.mix(fallback, std.textureSampleLevel(sheltered.$, blend.$, uvw, 0), inside);
  };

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

    fill(pass: TgpuComputePass) {
      shelter.with(pass).dispatchWorkgroups(SHELTER / 4, SHELTER / 4, LAYERS / 4);
    },
  };
}
