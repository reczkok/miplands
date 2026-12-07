import { readback } from '@typegpu/kit';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { glassy, Kind, leafy, STOREYS, VOLUME, woody } from '../../world/cells.ts';
import { GROVE, heightOf, kindOf } from '../../world/land.ts';
import { bottomOf } from '../../world/runs.ts';
import { MARGIN, SPAN, type Terrain } from '../../terrain/terrain.ts';
import * as foliage from '../foliage.ts';
import { REGIONS } from '../lod.ts';
import type { Columns } from './columns.ts';
import { CHUNK, Draw, DRAW, GLASS_FACES, inVolume, LISTED, STARTS, VOLUME_FACES } from './layout.ts';
import {
  AXES,
  axisOf,
  BEHIND,
  cornerShade,
  crownBits,
  DEPTH_AT,
  dryBits,
  Face,
  GROUND,
  INNER,
  NO_TRUNK,
  OAKEN,
  occlusionOf,
  OPEN,
  PAST,
  ROOF,
  shadeOf,
  shapeOf,
  sidesOf,
  towards,
  turnedCrown,
} from './pack.ts';

/**
 * The list every region's faces go into, and the volume's own listing: a kernel that lists every
 * exposed cell side of the volume, with the occlusion of its corners, and pads its last run.
 */
export function createMesher(root: TgpuRoot, terrain: Terrain, columns: Columns, listed = LISTED) {
  const { where, voxelAt, uneditedAt, recipes } = terrain;
  const { map, columnAt, blockAt, countIn, runAt, solidIn } = columns;
  const list = root.createBuffer(d.arrayOf(Face, listed)).$usage('storage');
  const glassList = root.createBuffer(d.arrayOf(Face, GLASS_FACES)).$usage('storage');
  const glassCount = root.createBuffer(d.atomic(d.u32)).$usage('storage');
  const glassRuns = root.createBuffer(d.arrayOf(d.u32, 5), (buffer) => buffer.patch([6])).$usage('storage', 'indirect');
  const draws = root
    .createBuffer(d.arrayOf(Draw, REGIONS), (buffer) => {
      // Mapped buffers start zeroed, so only the nonzero fields are written
      const firsts: Record<number, { instanceCount: number; firstVertex: number }> = {};
      for (let region = 0; region < REGIONS; region++) {
        firsts[region] = { instanceCount: 1, firstVertex: region > 0 && STARTS[region]! < listed ? STARTS[region]! * 6 : 0 };
      }
      buffer.patch(firsts);
    })
    .$usage('storage', 'indirect');
  // Copy during decode because the mapping expires when decode returns
  const counted = readback.create(root, draws, { bytes: true, decode: (bytes) => new Uint32Array(bytes.slice(0)) });
  const faces = list.as('mutable');
  const glassFaces = glassList.as('mutable');
  const glassCountOut = glassCount.as('mutable');
  const glassRunsOut = glassRuns.as('mutable');
  const counts = draws.as('mutable');

  /**
   * A leaf face's crown, as `leafTrunk` turns it back into a trunk. A world tree's boxes name its
   * `trunk` among the four groves round the face; a bench tree's leaves turn out from its cluster's
   * middle; any other's take the nearest trunk of the four groves round the face, or the nearest
   * world oak's: most often the same, so the others are read only where it is none.
   */
  const crownOf = (corner: d.v3i, direction: number, size: d.v2i, kind: number, trunk: d.v2i) => {
    'use gpu';
    const along = sidesOf(direction & 7);
    const middle =
      d.vec2f(corner.xz) +
      d.vec2f(AXES.$[along.x].xz) * (d.f32(size.x) * 0.5) +
      d.vec2f(AXES.$[along.y].xz) * (d.f32(size.y) * 0.5) -
      d.vec2f(towards(direction & 7).xz) * 0.5;
    const oaken = kind === Kind.leaf || kind === Kind.rust;
    if (trunk.x !== NO_TRUNK) {
      const off = std.clamp(std.bitShiftRight(trunk, d.vec2u(3)) - d.vec2i(std.floor(middle / GROVE - 0.5)), d.vec2i(), d.vec2i(1));
      return d.u32(off.x + off.y * 2) + std.select(d.u32(0), OAKEN, oaken);
    }
    const out = middle - recipes.centreNear(d.vec3f(middle.x, d.f32(corner.y) + 0.5, middle.y), d.vec2f(middle));
    if (std.dot(out, out) > 0) return turnedCrown(out);
    let grove = d.u32(0);
    let near = d.f32(1e9);
    for (let n = d.u32(0); n < 4; n++) {
      const far = std.distance(foliage.trunkAround(middle, n), middle);
      if (far < near) {
        near = far;
        grove = n;
      }
    }
    if (!oaken) return grove;
    let oak = d.f32(1e9);
    let crown = grove;
    for (let k = d.u32(0); k < 4; k++) {
      const n = (grove + k) % 4;
      const at = foliage.trunkAround(middle, n);
      const far = std.distance(at, middle);
      if (far >= oak) continue;
      const held = std.clamp(d.vec2i(std.floor(at)) - where.$.levels[0].xy, d.vec2i(), d.vec2i(SPAN - 1));
      if (recipes.replaces(map.$[d.u32(held.y) * SPAN + d.u32(held.x)])) {
        oak = far;
        crown = OAKEN + n;
        if (k === 0) break;
      }
    }
    return crown;
  };
  const faceOf = tgpu.fn(
    [d.u32, d.vec3i, d.u32, d.vec2i, d.u32, d.u32, d.vec2i],
    Face,
  )((region, corner, direction, size, kind, shade, trunk) => {
    'use gpu';
    let crown = d.u32(0);
    if (leafy(kind)) crown = crownOf(corner, direction, size, kind, trunk);
    return Face({
      x: corner.x,
      z: corner.z,
      shape: shapeOf(size, direction, kind, crown),
      shade: shadeOf(shade, kind, region, d.u32(corner.y)),
    });
  });

  const append = (made: d.Infer<typeof Face>) => {
    'use gpu';
    const slot = std.intdiv(std.atomicAdd(counts.$[0].vertexCount, 6), 6);
    if (slot >= VOLUME_FACES) {
      std.atomicSub(counts.$[0].vertexCount, 6);
      std.atomicAdd(counts.$[0].lost, 1);
      return;
    }
    faces.$[slot] = Face(made);
  };
  const appendGlass = (made: d.Infer<typeof Face>) => {
    'use gpu';
    const slot = std.atomicAdd(glassCountOut.$, 1);
    if (slot < GLASS_FACES) glassFaces.$[slot] = Face(made);
  };
  const solidAt = tgpu.fn(
    [d.vec3i],
    d.bool,
  )((p) => {
    'use gpu';
    const y = p.y + where.$.floor;
    if (y < 0) return true;
    if (!inVolume(p)) return solidIn(0, p.xz + MARGIN, y);
    const k = voxelAt(p);
    return k !== 0 && k !== Kind.lamp && !glassy(k);
  });
  const listVolume = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [8, 8, 4],
      in: { id: d.builtin.globalInvocationId },
    })(({ id }) => {
      'use gpu';
      if (id.x >= VOLUME || id.y >= VOLUME || id.z >= STOREYS) return;
      const p = d.vec3i(id.xzy);
      const kind = voxelAt(p);
      if (kind === 0 || kind === Kind.lamp) return;
      const volume = where.$.levels[0].xy + MARGIN;
      const corner = d.vec3i(volume.x, where.$.floor, volume.y);
      const column = columnAt(0, p.xz + MARGIN);
      const dry = dryBits(column);
      if (glassy(kind)) {
        // Skip internal glass faces against opaque solids and matching panes
        for (let direction = d.u32(0); direction < 6; direction++) {
          const axis = axisOf(direction);
          const step = towards(direction);
          const front = p + step;
          if (solidAt(front)) continue;
          if (inVolume(front) && voxelAt(front) === kind) continue;
          const least = corner + p + AXES.$[axis] * d.i32(1 - (direction & 1));
          appendGlass(faceOf(0, least, direction, d.vec2i(1), kind, OPEN | dry, d.vec2i(NO_TRUNK)));
        }
        return;
      }

      // Count leaves across gaps and branches so a leaf above a limb receives light at its actual crown height
      let crowned = d.u32(OPEN);
      if (leafy(kind)) {
        let under = d.i32(0);
        let over = d.i32(0);
        for (let n = 1; n <= 7; n++) {
          if (p.y - n >= 0 && leafy(voxelAt(p - d.vec3i(0, n, 0)))) under = n;
          if (p.y + n < STOREYS && leafy(voxelAt(p + d.vec3i(0, n, 0)))) over = n;
        }
        crowned = crownBits(under, over);
      }
      for (let direction = d.u32(0); direction < 6; direction++) {
        const axis = axisOf(direction);
        const step = towards(direction);
        const front = p + step;
        const along = sidesOf(direction);
        const u = AXES.$[along.x];
        const v = AXES.$[along.y];

        // A face shows through leaves as deep as `INNER` of them in front of it, out to the air;
        // the ground's and blocks' faces also where one of those leaves meets the air beside it, as
        // a leaf set into the ground does, whose holes show the walls round it
        let depth = d.u32(0);
        let hidden = false;
        let through = d.vec3i(front);
        for (let n = 0; n <= INNER; n++) {
          if (!solidAt(through)) break;
          if (n === INNER || !inVolume(through) || !leafy(voxelAt(through))) {
            hidden = true;
            break;
          }
          depth += 1;
          if (!woody(kind) && !(solidAt(through + u) && solidAt(through - u) && solidAt(through + v) && solidAt(through - v))) break;
          through += step;
        }
        if (hidden) continue;
        const lowU = solidAt(front - u);
        const highU = solidAt(front + u);
        const lowV = solidAt(front - v);
        const highV = solidAt(front + v);
        const occlusion = occlusionOf(
          cornerShade(lowU, lowV, solidAt(front - u - v)),
          cornerShade(highU, lowV, solidAt(front + u - v)),
          cornerShade(lowU, highV, solidAt(front - u + v)),
          cornerShade(highU, highV, solidAt(front + u + v)),
        );
        const least = corner + p + AXES.$[axis] * d.i32(1 - (direction & 1));

        // A face whose air has a stretch of level 0's over it reads the sky under it out of the field
        const air = d.f32(corner.y + front.y) + 0.5;
        let roofed = d.u32(0);
        const block = blockAt(0, front.xz + MARGIN);
        if (block !== 0 && !leafy(kind)) {
          const count = countIn(block, 0);
          for (let i = d.u32(0); i < count; i++) {
            if (d.f32(bottomOf(runAt(block, i))) > air) roofed = ROOF;
          }
        }
        // A column's top shades as the land's look only where it is of the kind the land made
        // there: a block placed on the lawn, a dug top or the bedrock keeps its own
        const ground =
          direction === 2 &&
          corner.y + p.y + 1 === heightOf(column) &&
          kind === kindOf(column) &&
          kind === kindOf(uneditedAt(corner.xz + p.xz));
        const behind = std.select(d.u32(0), BEHIND, depth > 0 && !leafy(kind));
        const leaves = crowned | (depth << DEPTH_AT);
        const shade = std.select(occlusion, leaves, leafy(kind)) | dry | std.select(d.u32(0), GROUND, ground);
        append(faceOf(0, least, direction | roofed | behind, d.vec2i(1), kind, shade, d.vec2i(NO_TRUNK)));
      }
    }),
  });

  /** Pad the last CHUNK with PAST so runs can share one index buffer */
  const volumeRuns = root.createBuffer(d.arrayOf(d.u32, 5), (buffer) => buffer.patch([CHUNK * 6])).$usage('storage', 'indirect');
  const volumeRunsOut = volumeRuns.as('mutable');
  const padVolume = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [64], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      const count = std.min(std.intdiv(std.atomicLoad(counts.$[0].vertexCount), 6), VOLUME_FACES);
      const runs = std.intdiv(count + CHUNK - 1, CHUNK);
      if (id.x === 0) {
        volumeRunsOut.$[1] = runs;
        glassRunsOut.$[1] = std.min(std.atomicLoad(glassCountOut.$), GLASS_FACES);
      }
      const row = count + id.x;
      if (row < runs * CHUNK) faces.$[row].shape = PAST;
    }),
  });

  const word = (region: number, at: number) => counted.latest?.[(region * DRAW) / 4 + at] ?? 0;
  return {
    list,
    glassList,
    draws,
    counted,
    faces,
    counts,
    faceOf,
    volumeRuns,
    glassRuns,
    room: (region: number) => ({ faces: word(region, 0) / 6, lost: word(region, 4), kept: word(region, 5), pages: word(region, 6) }),
    /** `room(region).kept` without the allocation, for per-frame checks */
    kept: (region: number) => word(region, 5),
    restart(regions: number) {
      if (regions & 1) glassCount.write(0);
      for (let region = 0; region < REGIONS; region++) {
        if ((regions >> region) & 1) draws.patch({ [region]: region > 0 ? { lost: 0, kept: 0 } : { vertexCount: 0, lost: 0 } });
      }
    },
    record(pass: TgpuComputePass) {
      listVolume.with(pass).dispatchWorkgroups(VOLUME / 8, VOLUME / 8, STOREYS / 4);
      padVolume.with(pass).dispatchWorkgroups(CHUNK / 64);
    },
    pipelines: [listVolume, padVolume],
    destroy() {
      for (const made of [list, glassList, glassCount, glassRuns, draws, counted, volumeRuns]) made.destroy();
    },
  };
}

export type Mesher = ReturnType<typeof createMesher>;
