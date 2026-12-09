import { passes, shading, type cameras, type Frame, type images, type Inject } from '@typegpu/kit';
import type { d, TgpuRenderCommands, TgpuRoot, TgpuUniform } from 'typegpu';
import type { Terrain } from '../terrain/terrain.ts';
import { CROWNS_REACH, FADE, FADING, fadeOf, HANDOVER, keptOf, QUARTERED, REGIONS, Shown, TURNS } from './lod.ts';
import type { Stands } from './stands.ts';
import { createCasters } from './faces/casters.ts';
import { createColumns } from './faces/columns.ts';
import { createCorners } from './faces/corners.ts';
import { createCull } from './faces/cull.ts';
import { createFades, Nearest } from './faces/fades.ts';
import { Corner, PAGE, plainly, POOL_PAGES, STARTS, volumeAlone } from './faces/layout.ts';
import { createMaterial } from './faces/material.ts';
import { createMesher } from './faces/mesher.ts';
import { createRings } from './faces/rings.ts';
import { createWoods } from './faces/woods.ts';

export { CROWNS_REACH, FADE, FADING, fadeOf, HANDOVER, keptOf, QUARTERED, REGIONS, Shown, TURNS };
export { APART, CAPTURES, type Capture, smoothedIn, turnedIn } from './faces/fades.ts';
export { CASTS, Felled, FELLED, LARGEST_BINDING, PAGE, POOL_PAGES, STARTS } from './faces/layout.ts';
export { PATTERNS } from './faces/material.ts';
export {
  AXES,
  axisOf,
  cornerOf,
  DIRECTION_SHIFT,
  faceKindOf,
  FLAT,
  GROUND,
  HEIGHT_AT,
  HUNG,
  INNER,
  kindShade,
  planeOf,
  REGION_AT,
  ROOF,
  sidesOf,
  towards,
} from './faces/pack.ts';
export { TWIGS_FADE, WOODS_NEAR } from './faces/woods.ts';

const primitive = { cullMode: 'back' } as const;
/** Draws several pipelines in order as one compound drawing */
const together = <P>(...drawings: readonly passes.Drawing<typeof Corner, P>[]): passes.Compound<P, d.Infer<typeof Corner>> => ({
  build(into) {
    const drawn = drawings.map((drawing) => into.add(drawing));
    return {
      draw(pass) {
        for (const one of drawn) one.draw(pass);
      },
      initAsync: async () => {
        await Promise.all(drawn.map((one) => one.initAsync()));
      },
      destroy() {
        for (const one of drawn) one.destroy();
      },
    };
  },
});

/** Coverage probes keep the per-channel max */
const MAX_BLEND = {
  color: { operation: 'max', srcFactor: 'one', dstFactor: 'one' },
  alpha: { operation: 'max', srcFactor: 'one', dstFactor: 'one' },
} as const;
/** Glass pass 1: multiplicative Beer-Lambert tint (`dst * src`) */
const GLASS_TINT_BLEND = {
  color: { operation: 'add', srcFactor: 'zero', dstFactor: 'src' },
  alpha: { operation: 'add', srcFactor: 'zero', dstFactor: 'one' },
} as const;
/** Glass pass 2: additive Fresnel specular, reflections and the iron frame */
const GLASS_REFLECT_BLEND = {
  color: { operation: 'add', srcFactor: 'one', dstFactor: 'one' },
  alpha: { operation: 'add', srcFactor: 'zero', dstFactor: 'one' },
} as const;

/**
 * Kernels list every exposed rectangle of the volume and of each level's ring, with corner
 * occlusion, and the drawings pull their vertices from that list.
 *
 * `shown` fields:
 * - `levels`: 1 tints each level, 2 and 3 fill fade bands with the finer or coarser level alone,
 *   `CAPTURES.unculled` and up take coverage-test captures
 * - `frame`: frames blended by TAA
 * - `drawn`: render size in pixels. `resolved` is its width over TAA's output width
 * - `world`: render scale relative to the preset, so pixel-measured switches do not move as it shrinks
 * - `focal`: in preset pixels
 * - `depths`: view distance is `depths.y / (depths.x - depth)`, from CPU near and far planes so far
 *   land keeps full precision
 * - `twigs`: 1 draws fine recipe twigs, 0 only load-bearing wood
 */
export function create(
  root: TgpuRoot,
  terrain: Terrain,
  shown: TgpuUniform<typeof Shown>,
  /** Culls ring faces and places land in every pass, the sun shadow included */
  eye: cameras.CameraBase,
  /** Target for the fading land's nearest depth */
  nearest: Parameters<typeof Nearest.bind>[0]['nearest'],
  /** Crowns take their colours from these */
  stands: Stands,
  /** `PATTERNS` layers of `public/blocks.png`. Plain when omitted */
  blocks?: readonly images.Picture[],
  options?: { readonly anisotropy?: number; readonly lean?: boolean; readonly time?: TgpuUniform<d.F32> },
) {
  const poolPages = options?.lean ? Math.max(1024, Math.floor(POOL_PAGES / 2)) : POOL_PAGES;
  const listed = STARTS[1]! + poolPages * PAGE;
  const columns = createColumns(terrain);
  const mesher = createMesher(root, terrain, columns, listed);
  const rings = createRings(root, terrain, columns, mesher, poolPages);
  const corners = createCorners(root, mesher.list, mesher.glassList, eye, columns);
  const cull = createCull(root, terrain, columns, corners, rings, shown, eye, poolPages);
  const casters = createCasters(root, terrain, corners, rings, cull, poolPages);
  const woods = createWoods(root, terrain, columns, shown);
  const fades = createFades(shown);

  const material = createMaterial(root, terrain, columns, shown, eye, stands, blocks, options?.anisotropy, options?.time);
  const { pixelOf, twigPixelOf, glassTintPixelOf, glassReflectPixelOf } = material;
  const volumeShaded = (): Inject => (cfg) =>
    volumeAlone()(cfg).with(shading.attenuation, material.pointReach).with(shading.reflect, material.stainedReflect);
  const laid = Nearest.bind(
    { nearest },
    { unshared: 'The fades read the nearest depth: give their passes `shared: { nearest: faces.nearest }`.' },
  );

  const volumeGeometry = {
    Vertex: Corner,
    primitive,
    indices: corners.chunkIndices,
    draw: (pass: TgpuRenderCommands) => pass.drawIndexedIndirect(mesher.volumeRuns, 0),
  };
  const glassGeometry = {
    Vertex: Corner,
    at: corners.glassCorner,
    primitive,
    indices: corners.chunkIndices,
    draw: (pass: TgpuRenderCommands) => pass.drawIndexedIndirect(mesher.glassRuns, 0),
  };
  const handoverGeometry = { ...volumeGeometry, at: corners.volumeAt('handing'), invariant: true, inject: plainly };

  /**
   * Ring faces outside fade bands draw twice: plain faces (stretch and lake faces last) in a
   * shader without leaf shading, then leaves in the shader shared with `fadingGeometry`
   */
  const ringGeometry = { Vertex: Corner, at: cull.ringAt, invariant: true, primitive, indices: corners.chunkIndices };
  const plainGeometry = { ...ringGeometry, ...cull.plain };
  const leafyGeometry = { ...ringGeometry, ...cull.leafy };
  /** Ring faces inside fade bands, one group drawn like stretch and lake faces */
  const fadingGeometry = { ...ringGeometry, ...cull.fading };

  const pipelines = [...mesher.pipelines, ...rings.pipelines, ...cull.pipelines, ...casters.pipelines, ...woods.pipelines];

  return {
    /**
     * Near volume depth prepass for `drawing`. Uncut faces go first without a fragment stage to keep
     * early depth tests, then the cutout leaves
     */
    depth: together(
      passes.drawing({
        label: 'opaque faces depth',
        ...volumeGeometry,
        at: corners.volumeAt('near', 'whole'),
        invariant: true,
        inject: plainly,
      }),
      passes.drawing({
        label: 'leafy faces depth',
        ...volumeGeometry,
        at: corners.volumeAt('near', 'holed'),
        cutout: material.holeIn,
        invariant: true,
        inject: plainly,
      }),
    ),
    /**
     * Shades volume faces where `depth` and `handoverDepth` kept them. `PUSH` moves fading ring
     * faces back, so `equal` only passes the volume's own pixels
     */
    drawing: passes.drawing({
      label: 'faces',
      ...volumeGeometry,
      at: corners.volumeAt('every'),
      pixelOf,
      color: passes.shaded,
      invariant: true,
      inject: volumeShaded,
      depthStencil: { depthWriteEnabled: false, depthCompare: 'equal' },
    }),
    /** Two-pass glass for `Kind.glass` and `Kind.stained`: Beer-Lambert tint, then additive Fresnel reflections */
    glass: together(
      passes.drawing({
        label: 'glass tint',
        ...glassGeometry,
        pixelOf: glassTintPixelOf,
        color: passes.shaded,
        blend: GLASS_TINT_BLEND,
        inject: volumeShaded,
        depthStencil: { depthWriteEnabled: false, depthCompare: 'greater' },
      }),
      passes.drawing({
        label: 'glass reflect',
        ...glassGeometry,
        pixelOf: glassReflectPixelOf,
        color: passes.shaded,
        blend: GLASS_REFLECT_BLEND,
        inject: volumeShaded,
        depthStencil: { depthWriteEnabled: false, depthCompare: 'greater' },
      }),
    ),
    /** Thin recipe wood near the eye */
    twigs: passes.drawing({ label: 'twigs', ...woods.bench, pixelOf: twigPixelOf, color: passes.shaded, inject: plainly }),
    /** Thin wood of world recipe trees inside the volume */
    woodTwigs: passes.drawing({ label: 'wood twigs', ...woods.world, pixelOf: twigPixelOf, color: passes.shaded, inject: plainly }),

    /** Nearest land depth in fade bands, read by the fading passes */
    nearest: laid,
    /** Lays the nearest depth from uncut fading faces */
    nearestDepth: [
      passes.drawing({ label: 'nearest handover depth', ...handoverGeometry }),
      passes.drawing({ label: 'nearest fading depth', ...fadingGeometry }),
    ] as const,
    /** Volume depth in the hand-over band to level 0, shaded later by `drawing` */
    handoverDepth: passes.drawing({ label: 'handover depth', ...handoverGeometry, cutout: fades.volumeDropped }),
    /** Ring faces outside fade bands: plain, then leafy */
    rings: together(
      passes.drawing({ label: 'plain rings', ...plainGeometry, pixelOf, color: passes.shaded }),
      passes.drawing({ label: 'leafy rings', ...leafyGeometry, pixelOf, color: passes.shaded }),
    ),
    /**
     * Fading ring faces draw a cutout depth pass, then an `equal` colour pass that discards nothing,
     * so dithered faces never shade hidden pixels. `PUSH` keeps two levels from sharing a depth
     */
    fadingDepth: passes.drawing({ label: 'fading ring depth', ...fadingGeometry, cutout: fades.ringDropped }),
    fading: passes.drawing({
      label: 'fading rings',
      ...fadingGeometry,
      pixelOf,
      color: passes.shaded,
      depthStencil: { depthWriteEnabled: false, depthCompare: 'equal' },
    }),

    /** Sun shadow casters for near regions: the volume through leaf holes, then the rings */
    casters: [
      passes.drawing({ label: 'volume shadows', ...volumeGeometry, at: corners.volumeCorner, cutout: material.castHoleIn }),
      passes.drawing({ label: 'face shadows', ...casters.geometry }),
    ] as const,
    /** Lists ring casters per shadow layer before `casters` draws */
    casting: casters.casting,
    twigCaster: passes.drawing({ label: 'twig shadows', ...woods.bench }),
    woodTwigCaster: passes.drawing({ label: 'wood twig shadows', ...woods.world }),

    propInk: material.propInk,
    lawnInk: material.lawnInk,
    /** Colour and block patterns for bark and wood knocked loose from the volume */
    timber: material.timber,
    /**
     * A felled tree's boxes, shaded as the volume's faces and the twigs it stood in, and lit by
     * the volume's point lights and sun as those are
     */
    felled: { ...material.felled, inject: volumeShaded },
    woods: { read: woods.read },
    levelsAt: fades.levelsAt,
    waterAt: columns.waterAt,

    /** Per-region face counts from the last readback */
    get counts() {
      return Array.from({ length: REGIONS }, (_, region) => mesher.room(region).faces);
    },
    /** Per-region faces dropped for capacity at the last readback */
    get lost() {
      return Array.from({ length: REGIONS }, (_, region) => mesher.room(region).lost);
    },
    /**
     * Last readback of list usage: per-region faces, losses and (for rings) kept tiles and pool
     * pages; total pool use; peak in-view runs against the pool; and peak shadow casters per layer
     */
    get capacity() {
      const regions = Array.from({ length: REGIONS }, (_, region) => mesher.room(region));
      return {
        regions,
        pool: { used: regions.reduce((sum, region) => sum + region.pages, 0), pages: poolPages },
        inView: { most: cull.most, room: poolPages },
        casters: casters.capacity,
      };
    },

    /**
     * For tests. Volume faces start at `STARTS[0]` (`counts` long). Ring faces live in `PAGE`-sized
     * pool pages from `STARTS[1]`, filled as `pages` says. A face's region is in its shade
     */
    list: mesher.list,
    /** Pool layout: free count, free stack, per-page fill, per-page next, then the cut */
    pages: rings.pagesBuffer,
    /** Per-ring tile lists as `Cluster`s, for tests that rewrite pool chains */
    clusters: rings.clusters,
    /** Last frame's in-view runs, one tile and page each */
    viewChunks: cull.viewChunks,
    /**
     * Coverage test probes drawn over the scene depth.
     * - `nearest`: max `1 / distance` of fading land at or behind the depth (red), the part a level
     *   keeps (green), and its tree faces (blue, alpha)
     * - `counted`: marks the channel `region % 4` for each region whose fragment passes `equal`, so a
     *   double-shaded pixel has two channels set
     */
    coverage: {
      nearest: [
        passes.drawing({
          label: 'coverage, nearest fading rings',
          ...fadingGeometry,
          pixelOf: fades.probes.nearestRing,
          color: passes.shaded,
          blend: MAX_BLEND,
          depthStencil: { depthWriteEnabled: false, depthCompare: 'less-equal' },
        }),
        passes.drawing({
          label: 'coverage, nearest hand-over',
          ...handoverGeometry,
          pixelOf: fades.probes.nearestHandover,
          color: passes.shaded,
          blend: MAX_BLEND,
          depthStencil: { depthWriteEnabled: false, depthCompare: 'less-equal' },
        }),
      ] as const,
      counted: [
        passes.drawing({
          label: 'coverage, fading rings drawn',
          ...fadingGeometry,
          pixelOf: fades.probes.ringMark,
          color: passes.shaded,
          blend: MAX_BLEND,
          depthStencil: { depthWriteEnabled: false, depthCompare: 'equal' },
        }),
        passes.drawing({
          label: 'coverage, hand-over drawn',
          ...handoverGeometry,
          cutout: fades.volumeDropped,
          pixelOf: fades.probes.handoverMark,
          color: passes.shaded,
          blend: MAX_BLEND,
          depthStencil: { depthWriteEnabled: false, depthCompare: 'equal' },
        }),
      ] as const,
    },

    /** Relist faces over freshly laid land. A stale-face probe turns this off */
    invalidates: rings.invalidates,
    /**
     * Run after the terrain passes. Relists regions in the `regions` bitmask and culls in-view ring
     * faces every frame, skipping rings the eye at `x, y, z` is too high above to see unfaded.
     * - `scrolled`: per level, relist only tiles whose columns the level did not keep
     * - `wet`: per ring, re-mark stretch and lake tiles whose water changed
     * - `laid`: the terrain's `touched` cells, whose tiles relist
     */
    record(frame: Frame, regions: number, scrolled: number, wet: number, x: number, y: number, z: number, laid?: ArrayLike<number>) {
      let wanting = 0;
      for (let region = 1; region < REGIONS; region++) if (mesher.kept(region)) wanting |= 1 << region;
      regions = rings.plan(regions, scrolled, wanting, laid);
      const land = terrain.landAt(x, z);
      woods.update(land === undefined ? undefined : y - land);
      cull.update(x, y, z);
      mesher.restart(regions);

      const pass = frame.encoder.beginComputePass();
      if (regions & 1) mesher.record(pass);
      rings.record(pass, regions);
      casters.record(pass, regions);
      woods.record(pass, regions);
      cull.record(pass, (regions | wet) >> 1 !== 0);
      pass.end();

      if (regions === 0) return;
      mesher.counted.request();
      mesher.counted.capture(frame);
      casters.capture(frame);
      cull.capture(frame);
    },
    initAsync: () => Promise.all(pipelines.map((pipeline) => pipeline.initAsync())),
    destroy() {
      for (const part of [mesher, rings, corners, cull, casters, woods, material]) part.destroy();
    },
  };
}

export type Faces = ReturnType<typeof create>;
