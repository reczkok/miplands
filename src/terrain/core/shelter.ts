import { cameras } from '@typegpu/kit';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { Kind, leafy, STOREYS, VOLUME } from '../../world/cells.ts';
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
 * field's texels there look 12 columns out without reaching its side, and read the same however
 * it moves.
 */
const SHELTERED = VOLUME / 2 - 12 - 12;
/** How much of the sky leaves overhead hide, and rock overhead. */
const LEAVES = 0.5;
const ROOFED = 0.15;
/** A run list's header holds its count of runs in its low 16 bits. */
const RUN_COUNT = 0xffff;

/** How far out, in columns, a point's air looks for what hides the sky, in eight directions. */
export const LOOKS = tgpu.const(d.arrayOf(d.f32, 4), [2, 4, 7, 12]);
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

/** The shelter field: how much of the sky the volume's air sees, which points near the eye read. */
export function create(root: TgpuRoot, { where, maps, volume }: ShelterInputs) {
  const { map } = maps;
  const { roof, voxelAt } = volume;
  /** How much of the sky the volume's air sees, from 0 deep under rock to 1 in the open. */
  const shelters = root
    .createTexture({ size: [SHELTER, SHELTER, LAYERS], dimension: '3d', format: 'rgba8unorm' })
    .$usage('storage', 'sampled');
  const sheltering = shelters.createView(d.textureStorage3d('rgba8unorm', 'write-only'));
  const sheltered = shelters.createView(d.texture3d(d.f32));
  const blend = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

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
   * Fills the shelter field from the roofs: a texel sees the sky over the horizon each of eight
   * ways, as rock and leaves raise it, less what stands over it. Rock hanging over the texel hides
   * the sky from overhead down to where it ends each way, or the last look it reaches; hanging
   * beside it, the band it spans. A texel inside rock stands for the air over it, so a surface
   * between two texels reads its own air from both.
   */
  const shelter = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [4, 4, 4],
      in: { id: d.builtin.globalInvocationId },
    })(({ id }) => {
      'use gpu';
      if (id.x >= SHELTER || id.y >= SHELTER || id.z >= LAYERS) return;
      const column = d.vec2i(id.xy * 2);
      let y = d.i32(id.z * RISE);
      for (; y < STOREYS - 1; y++) {
        const kind = voxelAt(d.vec3i(column.x, y, column.y));
        if (kind === Kind.air || leafy(kind)) break;
      }
      const eye = d.f32(where.$.floor + y) + 0.5;
      const own = coverAt(column, eye);
      const hung = own.y < 1e4;
      let open = d.f32(0);
      for (let way = 0; way < 8; way++) {
        const angle = (d.f32(way) * Math.PI) / 4;
        const toward = d.vec2f(std.cos(angle), std.sin(angle));
        let rock = d.f32(0);
        let leaves = d.f32(0);
        let covered = hung;
        let reach = d.f32(1);
        for (let step = 0; step < 4; step++) {
          const far = LOOKS.$[step];
          const at = std.clamp(column + d.vec2i(std.round(toward * far)), d.vec2i(), d.vec2i(VOLUME - 1));
          const cover = coverAt(at, eye);
          rock = std.max(rock, hiddenBy(cover, eye, far));
          const crown = std.max(d.f32(roof.$[at.y * VOLUME + at.x].y) - eye, 0);
          leaves = std.max(leaves, (crown * crown) / (crown * crown + far * far));
          if (covered && cover.y < 1e4) reach = far;
          else covered = false;
        }
        if (hung) rock = std.max(rock, overhead(reach, own.y - eye));
        open += (1 - rock) * (1 - LEAVES * leaves);
      }
      open /= 8;
      const over = roof.$[column.y * VOLUME + column.x];
      if (!hung && d.f32(over.x) > eye) open *= ROOFED;
      else if (d.f32(over.y) > std.max(eye, d.f32(over.x))) open *= 1 - LEAVES;
      std.textureStore(sheltering.$, id, d.vec4f(open, 0, 0, 1));
    }),
  });

  /** How much a point reads the shelter field rather than its own sky, from 1 near the eye to 0. */
  const fieldIn = (point: d.v3f) => {
    'use gpu';
    const off = std.abs(point - cameras.current.$.position);
    return std.saturate((SHELTERED - std.max(std.max(off.x, off.y), off.z)) / 8);
  };

  /** How much of the sky a point near the eye sees, from 0 to 1, easing to `outside` further out. */
  const shelterAt = (point: d.v3f, outside: number) => {
    'use gpu';
    const inside = fieldIn(point);
    if (inside <= 0) return outside;
    const local = point.xz - d.vec2f(where.$.levels[0].xy + MARGIN);
    // A texel stands for the cell at its corner, the first of its two columns and four cells up
    const texel = (d.vec3f(local.x, local.y, point.y - d.f32(where.$.floor)) - 0.5) / d.vec3f(2, 2, RISE);
    const uvw = (texel + 0.5) / d.vec3f(SHELTER, SHELTER, LAYERS);
    return std.mix(outside, std.textureSampleLevel(sheltered.$, blend.$, uvw, 0).x, inside);
  };

  return {
    shelters,
    shelter,
    fieldIn,
    shelterAt,

    /** Fills the shelter field from the volume's cells and roofs. */
    fill(pass: TgpuComputePass) {
      shelter.with(pass).dispatchWorkgroups(SHELTER / 4, SHELTER / 4, LAYERS / 4);
    },
  };
}
