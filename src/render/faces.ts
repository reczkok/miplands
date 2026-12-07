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
export { CASTS, LARGEST_BINDING, PAGE, POOL_PAGES, STARTS } from './faces/layout.ts';
export { PATTERNS } from './faces/material.ts';
export { AXES, cornerOf, DIRECTION_SHIFT, faceKindOf, FLAT, GROUND, HEIGHT_AT, HUNG, kindShade, REGION_AT, ROOF, sidesOf, towards } from './faces/pack.ts';
export { WOODS_NEAR } from './faces/woods.ts';

const primitive = { cullMode: 'back' } as const;
/** Draws `drawings` one after another as one drawing, each its own pipeline. */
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
/** Blends a coverage probe's marks, the largest of each channel. */
const MAX_BLEND = { color: { operation: 'max', srcFactor: 'one', dstFactor: 'one' }, alpha: { operation: 'max', srcFactor: 'one', dstFactor: 'one' } } as const;
/** Pass 1 of physical optical glass: hardware Beer–Lambert multiplicative transmission (`dst * src`). */
const GLASS_TINT_BLEND = {
  color: { operation: 'add', srcFactor: 'zero', dstFactor: 'src' },
  alpha: { operation: 'add', srcFactor: 'zero', dstFactor: 'one' },
} as const;
/** Pass 2 of physical optical glass: additive Fresnel specular, sky/world reflections, and opaque outer iron frame. */
const GLASS_REFLECT_BLEND = {
  color: { operation: 'add', srcFactor: 'one', dstFactor: 'one' },
  alpha: { operation: 'add', srcFactor: 'zero', dstFactor: 'one' },
} as const;

/**
 * Creates the terrain's faces: kernels that list every exposed rectangle of the volume and of
 * each level's ring, with the occlusion of its corners, and the drawings that pull their vertices
 * from the list.
 *
 * `shown` says what the faces show: `levels` 1 tints each level its own colour, 2 and 3 fill the
 * bands between levels with the finer or the coarser alone, and from `CAPTURES.unculled` on it
 * takes the coverage test's captures; `frame` counts the frames TAA blends; `drawn` is the size of
 * the picture drawn, in pixels, and `resolved` its width over the picture TAA resolves, which turns
 * a drawn pixel's measures into a shown one's; `world` the share of each side of the preset's
 * picture the world is drawn at, which turns a drawn pixel's measures into the preset's, so no
 * switch measured in pixels comes nearer as it shrinks; `focal` is in the preset's pixels; a depth
 * lies `depths.y / (depths.x - depth)` ahead of the eye, from the projection's near and far planes
 * on the CPU, which keeps the far land's distance as exact as its depth; and `twigs` 1 draws the
 * recipe trees' fine twigs, 0 only the wood that carries a mass.
 */
export function create(
  root: TgpuRoot,
  terrain: Terrain,
  shown: TgpuUniform<typeof Shown>,
  /**
   * The eye the rings are drawn for, which keeps only the faces it may see and places the land
   * in every pass, the sun's shadow too, as it sees it.
   */
  eye: cameras.CameraBase,
  /** The depth target the fading land's nearest depth is laid into, as it stands now. */
  nearest: Parameters<typeof Nearest.bind>[0]['nearest'],
  /** The stands round the eye, which the crowns take their colours from. */
  stands: Stands,
  /** The faces' patterns, `PATTERNS` layers of `public/blocks.png`. Default plain. */
  blocks?: readonly images.Picture[],
  options?: { readonly anisotropy?: number; readonly lean?: boolean; readonly time?: TgpuUniform<d.F32> },
) {
  const poolPages = options?.lean ? Math.max(1024, Math.floor(POOL_PAGES / 2)) : POOL_PAGES;
  const listed = STARTS[1]! + poolPages * PAGE;
  const columns = createColumns(terrain);
  const mesher = createMesher(root, terrain, columns, listed);
  const rings = createRings(root, terrain, columns, mesher, poolPages);
  const corners = createCorners(root, mesher.list, eye, columns);
  const cull = createCull(root, terrain, columns, corners, rings, shown, eye, poolPages);
  const casters = createCasters(root, terrain, corners, rings, cull, poolPages);
  const woods = createWoods(root, terrain, columns, shown);
  const fades = createFades(shown);
  const material = createMaterial(root, terrain, columns, shown, eye, stands, blocks, options?.anisotropy, options?.time);
  const { pixelOf, twigPixelOf, glassTintPixelOf, glassReflectPixelOf } = material;
  const volumeShaded = (): Inject => (cfg) => volumeAlone()(cfg).with(shading.attenuation, material.pointReach).with(shading.reflect, material.stainedReflect);
  const laid = Nearest.bind({ nearest }, { unshared: 'The fades read the nearest depth: give their passes `shared: { nearest: faces.nearest }`.' });

  const volumeGeometry = { Vertex: Corner, primitive, indices: corners.chunkIndices, draw: (pass: TgpuRenderCommands) => pass.drawIndexedIndirect(mesher.volumeRuns, 0) };
  const handoverGeometry = { ...volumeGeometry, at: corners.volumeAt('handing'), invariant: true, inject: plainly };
  /**
   * The rings' faces in view clear of where their levels fade, in two draws: the plain faces, the
   * ones near stretches and lakes after the rest, in a shader that holds no leaves' shading, then
   * the leaves, in the shader `fadingGeometry`'s colour shares.
   */
  const ringGeometry = { Vertex: Corner, at: cull.ringAt, invariant: true, primitive, indices: corners.chunkIndices };
  const plainGeometry = { ...ringGeometry, ...cull.plain };
  const leafyGeometry = { ...ringGeometry, ...cull.leafy };
  /** The rings' faces in view where their levels fade, all in one group, drawn as faces near stretches and lakes. */
  const fadingGeometry = { ...ringGeometry, ...cull.fading };
  const pipelines = [...mesher.pipelines, ...rings.pipelines, ...cull.pipelines, ...casters.pipelines, ...woods.pipelines];

  return {
    propInk: material.propInk,
    lawnInk: material.lawnInk,
    /** How many faces each region held when its list was last read back. */
    get counts() {
      return Array.from({ length: REGIONS }, (_, region) => mesher.room(region).faces);
    },
    /** How many faces each region lost to its capacity when its list was last read back. */
    get lost() {
      return Array.from({ length: REGIONS }, (_, region) => mesher.room(region).lost);
    },
    /**
     * The lists' room as last read back: each region's faces, the faces it lost and, for a ring,
     * the tiles that kept their last list and the pool's pages it holds; the pool's pages in use
     * of all it has; the most runs of the rings' faces in view a frame opened, of the pool's
     * pages, which holds them all; and the most casters a layer of the sun's shadow listed and
     * lost, of the room its list has.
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
     * Every region's faces, for tests that read what was listed: the volume's from `STARTS[0]`, as
     * many as `counts` read, and the rings' in the pool's pages of `PAGE` from `STARTS[1]`, each
     * holding as many as its fill in `pages`, a face's region in its shade.
     */
    list: mesher.list,
    /** The rings' pool: its free pages, a word, then their stack, each page's fill and each page's next, a word a page, then its cut. */
    pages: rings.pagesBuffer,
    /** Each ring's tiles' lists, as `Cluster` holds one, for tests that rewrite the pool's chains. */
    clusters: rings.clusters,
    /** The runs of the rings' faces in view the last frame opened, a tile and a page each. */
    viewChunks: cull.viewChunks,
    waterAt: columns.waterAt,
    /**
     * The volume's faces near the eye in depth alone, their leaves' holes cut, for `drawing` to
     * shade only the face each pixel keeps: first every face no hole cuts, with no fragment stage,
     * so their depth tests stay early, then the crowns' outer leaves behind them, which cut theirs.
     */
    depth: together(
      passes.drawing({ label: 'opaque faces depth', ...volumeGeometry, at: corners.volumeAt('near', 'whole'), invariant: true, inject: plainly }),
      passes.drawing({ label: 'leafy faces depth', ...volumeGeometry, at: corners.volumeAt('near', 'holed'), cutout: material.holeIn, invariant: true, inject: plainly }),
    ),
    /**
     * Every face of the volume, near and out where it hands over, shaded where `depth` and
     * `handoverDepth` kept it: no ring's face fading in lies at a volume face's depth, as `PUSH`
     * sets each back, so `equal` passes only the volume's own pixels kept.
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
    /** Physically-based 2-pass optical architectural glass (`Kind.glass`, `Kind.stained`): Beer–Lambert tint + additive Fresnel reflections. */
    glass: together(
      passes.drawing({
        label: 'glass tint',
        ...volumeGeometry,
        at: corners.volumeAt('every', 'glass'),
        pixelOf: glassTintPixelOf,
        color: passes.shaded,
        blend: GLASS_TINT_BLEND,
        inject: volumeShaded,
        depthStencil: { depthWriteEnabled: false, depthCompare: 'greater' },
      }),
      passes.drawing({
        label: 'glass reflect',
        ...volumeGeometry,
        at: corners.volumeAt('every', 'glass'),
        pixelOf: glassReflectPixelOf,
        color: passes.shaded,
        blend: GLASS_REFLECT_BLEND,
        inject: volumeShaded,
        depthStencil: { depthWriteEnabled: false, depthCompare: 'greater' },
      }),
    ),
    /** The recipes' thin wood near the eye, as the volume's wood. */
    twigs: passes.drawing({ label: 'twigs', ...woods.bench, pixelOf: twigPixelOf, color: passes.shaded, inject: plainly }),
    /** The world's recipe trees' thin wood where the volume reaches them. */
    woodTwigs: passes.drawing({ label: 'wood twigs', ...woods.world, pixelOf: twigPixelOf, color: passes.shaded, inject: plainly }),
    /** The world's recipe trees the volume reaches. */
    woods: { read: woods.read },
    /** The nearest depth of the land where levels fade, which the passes that fade read. */
    nearest: laid,
    levelsAt: fades.levelsAt,
    /** The faces where levels fade, as depth alone and whole, laying that nearest depth. */
    nearestDepth: [
      passes.drawing({ label: 'nearest handover depth', ...handoverGeometry }),
      passes.drawing({ label: 'nearest fading depth', ...fadingGeometry }),
    ] as const,
    /**
     * The depth of the volume's faces out where it gives way to level 0's ring, as the rings'
     * fading faces lay theirs, which `drawing` shades.
     */
    handoverDepth: passes.drawing({ label: 'handover depth', ...handoverGeometry, cutout: fades.volumeDropped }),
    /** The rings' faces in view that stand clear of where their levels fade: the plain faces, then the leaves. */
    rings: together(
      passes.drawing({ label: 'plain rings', ...plainGeometry, pixelOf, color: passes.shaded }),
      passes.drawing({ label: 'leafy rings', ...leafyGeometry, pixelOf, color: passes.shaded }),
    ),
    /**
     * The rings' faces in view where their levels fade from each into the next, in two drawings:
     * first the depth of the pixels each keeps, then their colour where that depth stands, so no
     * pixel behind nearer land is shaded, as it would be behind faces that drop pixels. The colour
     * pass drops nothing itself: `equal` passes only the kept depth, and `PUSH` keeps two levels'
     * level land from sharing it.
     */
    fadingDepth: passes.drawing({ label: 'fading ring depth', ...fadingGeometry, cutout: fades.ringDropped }),
    fading: passes.drawing({ label: 'fading rings', ...fadingGeometry, pixelOf, color: passes.shaded, depthStencil: { depthWriteEnabled: false, depthCompare: 'equal' } }),
    /**
     * For the coverage test, drawn after the scene over its depth. `nearest` keeps, as the largest
     * `1 / distance`, the fading land at or behind each pixel's depth in red and the part of it a
     * level keeps in green, and of that, the trees' faces in blue and alpha; `counted` marks, in
     * the channel of its region's place among each four, each region whose fading fragment passes
     * `equal` there, as the colour passes draw them, so a pixel two regions shade has two channels
     * marked and one region's faces meeting have one.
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
    /** The near regions alone, for the sun's shadow: the volume's, through its leaves' holes, and the rings'. */
    casters: [
      passes.drawing({ label: 'volume shadows', ...volumeGeometry, at: corners.volumeCorner, cutout: material.castHoleIn }),
      passes.drawing({ label: 'face shadows', ...casters.geometry }),
    ] as const,
    /** The near rings' casters, which a layer of the sun's shadow lists before it draws `casters`. */
    casting: casters.casting,
    twigCaster: passes.drawing({ label: 'twig shadows', ...woods.bench }),
    woodTwigCaster: passes.drawing({ label: 'wood twig shadows', ...woods.world }),
    /** Whether the lays list the faces over the land they laid again, which a probe of stale faces switches off. */
    invalidates: rings.invalidates,

    /**
     * Lists the faces of the regions `regions` has a bit for, after the terrain's own passes, and
     * every frame the rings' faces in view, leaving out a ring the eye at `x, y, z` stands higher
     * over than where it has faded out, over all its land that could be that near. A ring that
     * only scrolled, as `scrolled` has a bit for each level, lists again only the tiles whose
     * columns its level did not keep. The tiles near stretches and lakes are marked again where a
     * ring's maps or water words changed, as `wet` has a bit for each ring whose water changed. A
     * ring lists again the tiles about the cells `laid` names, the terrain's `touched`.
     */
    record(frame: Frame, regions: number, scrolled: number, wet: number, x: number, y: number, z: number, laid?: ArrayLike<number>) {
      let wanting = 0;
      for (let region = 1; region < REGIONS; region++) if (mesher.room(region).kept) wanting |= 1 << region;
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
