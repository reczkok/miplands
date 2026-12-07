import { bindings, cameras } from '@typegpu/kit';
import { d, std, type TgpuUniform } from 'typegpu';
import { randf } from '@typegpu/noise';
import { VIEW } from '../../app/reach.ts';
import { leafy, woody } from '../../world/cells.ts';
import { levelReach, LEVELS, spacingOf } from '../../terrain/terrain.ts';
import { FADE, fadeOf, HANDOVER, REGIONS, Shown, SLIDING, SMOOTH_AT } from '../lod.ts';
import { Corner, Seen } from './layout.ts';
import { faceKindOf, regionOf } from './pack.ts';

/**
 * The coverage test's captures of one frame, each changing one more thing than the last: every
 * ring's faces in a drawn level listed whatever the view; the fades split at half, without the
 * dither; and every level drawn whole where it fades, so a pixel empty in one and full in the next
 * finds its cause
 */
export const CAPTURES = { unculled: 4, split: 5, whole: 6 } as const;
export type Capture = keyof typeof CAPTURES;

/**
 * The depth of the nearest land where levels fade, laid undithered before the fades: the two
 * representations a pixel trades between fade from that land's point on its ray, so one of them
 * keeps the pixel. A face farther or nearer than that point by more than `APART` of its own
 * distance lies behind other land or in front of it, and fades from its own point
 */
export const Nearest = bindings.layout({ nearest: { texture: d.textureDepth2d() } });
export const APART = 0.25;
const Anchored = d.struct({ anchor: d.vec3f, point: d.vec3f });

/**
 * How much further back each level's fading faces lie than the level before, as a share of their
 * reversed depth, so the step scales as a float's ulp does: 512 ulps of 1.0, a few cells at the
 * farthest level. It lets the fades' colour pass go without a cutout: where two levels' land lies
 * level, both would pass its `equal` test, their depths differing there by up to a hundred ulps
 */
export const PUSH = 2 ** -14;

/**
 * Over this many of its cells before a level starts to fade into the next, its land's look turns
 * to the coarser level's, so the two trade pixels that look alike
 */
export const PARENT = 24 * VIEW;

export const turnedIn = (region: number, reach: number) => {
  'use gpu';
  if (region < SLIDING) return d.f32(0);
  const cell = spacingOf(std.max(d.i32(region) - 1, 0));
  return std.saturate((reach / cell - FADE + PARENT) / PARENT) * d.f32(region < REGIONS - 1);
};
export const smoothedIn = (region: number, reach: number) => {
  'use gpu';
  const turning = turnedIn(region, reach) * d.f32(region === SLIDING);
  return std.select(turning, 1, region >= SMOOTH_AT);
};
export const reachFrom = (point: d.v3f) => {
  'use gpu';
  return levelReach(std.abs(point - cameras.current.$.position));
};

/** How far from the eye a point lies for the volume's hand-over, the largest of its three ways */
export const handReachFrom = (point: d.v3f) => {
  'use gpu';
  const off = std.abs(point - cameras.current.$.position);
  return std.max(std.max(off.x, off.z), off.y);
};
export const handing = (reach: number) => {
  'use gpu';
  return std.saturate((reach - HANDOVER[0]) / (HANDOVER[1] - HANDOVER[0]));
};

/** How far a ring at `reach` has faded out to the coarser level, the last ring apart */
export const fadedOf = (region: number, reach: number) => {
  'use gpu';
  return fadeOf(std.max(d.i32(region) - 1, 0), reach) * d.f32(region > 0 && region < REGIONS - 1);
};

export function createFades(shown: TgpuUniform<typeof Shown>) {
  const patternAt = (pixel: d.v2f) => {
    'use gpu';
    randf.seed3(d.vec3f(std.floor(pixel), shown.$.frame));
    return randf.sample();
  };
  const shownFade = (fade: number, into: boolean) => {
    'use gpu';
    const levels = shown.$.levels;
    if (levels < 2 || levels === CAPTURES.unculled) return fade;
    if (levels === 2) return d.f32(fade >= 1);
    if (levels === 3) return d.f32(fade > 0);
    if (levels === CAPTURES.split) return d.f32(fade >= 0.5);
    return d.f32(into);
  };
  /**
   * Whether a pixel drops where `out` of the face fades out and `1 - into` has yet to fade in, by
   * one threshold per pixel that every pair of levels shares, and that moves on each frame TAA
   * takes so its history blends the pair. It is drawn from the pixel and the frame as integers,
   * so the pass that lays a fade's depth and the pass that shades it drop the same pixels. With
   * `levels` at 2 the finer level fills each band alone, at 3 the coarser
   */
  const dropped = (corner: d.Infer<typeof Corner>, fade: d.v2f) => {
    'use gpu';
    const pattern = patternAt(corner.position.xy);
    return pattern < shownFade(fade.x, false) || pattern >= shownFade(fade.y, true);
  };

  const aheadOf = (depth: number) => {
    'use gpu';
    return shown.$.depths.y / (shown.$.depths.x - depth);
  };
  /**
   * Where a pixel at `pixel` fades from, its anchor, and its own point along the same ray, so
   * `ringFade` and `levelsAt` cast the pixel's ray once. The anchor lies at the depth `own` of
   * what the pixel draws, or at `nearer`, the nearest fading land's, when that is close
   */
  const pointsOf = (pixel: d.v2f, own: number, nearer: number) => {
    'use gpu';
    const view = cameras.current.$;
    const across = (pixel / shown.$.drawn) * 2 - 1;
    const direction = cameras.rayOf(view, d.vec2f(across.x, -across.y)).direction;
    const forward = std.dot(direction, cameras.forwardOf(view));
    const ahead = aheadOf(own);
    const nearest = aheadOf(nearer);
    const anchor = std.select(ahead, nearest, std.abs(nearest - ahead) <= ahead * APART);
    return Anchored({ anchor: view.position + direction * (anchor / forward), point: view.position + direction * (ahead / forward) });
  };
  /**
   * How far `level` has faded at a pixel, from its anchor. Past where the level's faces are culled
   * no face of it draws the pixel, so there, as its own point says, it has faded wholly, whatever
   * the anchor says
   */
  const fadedAt = (level: number, at: d.Infer<typeof Anchored>) => {
    'use gpu';
    return std.select(fadeOf(level, reachFrom(at.anchor)), 1, fadeOf(level, reachFrom(at.point)) >= 1);
  };
  const fadingFrom = (corner: d.Infer<typeof Corner>) => {
    'use gpu';
    return pointsOf(corner.position.xy, corner.position.z, std.textureLoad(Nearest.$.nearest, d.vec2i(corner.position.xy), 0));
  };

  /**
   * The levels whose rings may keep the land a pixel draws at depth `land`, with `nearer` the
   * nearest depth the fades laid there, from the anchor its fades take: the finer and the coarser,
   * one level twice outside a band. The far water draws both there, so whichever the land keeps,
   * the water over its bed is drawn
   */
  const levelsAt = (pixel: d.v2f, land: number, nearer: number) => {
    'use gpu';
    const at = pointsOf(pixel, land, nearer);
    let octave = d.i32(std.floor(std.log2(std.max(reachFrom(at.anchor), 1) / FADE)));
    // Land a third further than its anchor may lie past where the next level's faces are culled
    if (fadeOf(octave + 1, reachFrom(at.point)) >= 1) octave += 1;
    if (octave < 0) return d.vec2i();
    if (octave >= LEVELS - 1) return d.vec2i(LEVELS - 1);
    const faded = fadedAt(octave, at);
    return d.vec2i(octave + d.i32(shownFade(faded, false) >= 1), octave + d.i32(shownFade(faded, true) > 0));
  };

  const volumeFade = (corner: d.Infer<typeof Corner>) => {
    'use gpu';
    const from = fadingFrom(corner).anchor;
    return d.vec2f(handing(handReachFrom(from)), 1);
  };
  const volumeDropped = (corner: d.Infer<typeof Corner>) => {
    'use gpu';
    return dropped(corner, volumeFade(corner));
  };
  /**
   * How far a ring's pixel has faded out towards the coarser level and in from the finer one, or
   * from the volume, as `dropped` takes it
   */
  const ringFade = (corner: d.Infer<typeof Corner>) => {
    'use gpu';
    const region = d.i32(regionOf(corner.shade));
    const at = fadingFrom(corner);
    // The outer ring stays opaque. Level 0 fades in from the volume
    let out = d.f32(0);
    if (region < REGIONS - 1) out = fadedAt(region - 1, at);
    let into = d.f32(0);
    if (region > 1) into = fadedAt(region - 2, at);
    else into = handing(handReachFrom(at.anchor));
    return d.vec2f(out, into);
  };
  const ringDropped = (corner: d.Infer<typeof Corner>) => {
    'use gpu';
    return dropped(corner, ringFade(corner));
  };

  const fadingIn = (fade: d.v2f) => {
    'use gpu';
    return fade.x < 1 && fade.y > 0 && (fade.x > 0 || fade.y < 1);
  };
  const treeFace = (shade: number) => {
    'use gpu';
    const kind = faceKindOf(shade);
    return leafy(kind) || woody(kind);
  };
  /** The coverage test's nearest fading land at a pixel, as `1 / distance`, from its fade: all of it, the part kept, and of those, a tree's */
  const nearestOf = (corner: d.Infer<typeof Corner>, fade: d.v2f, kept: boolean) => {
    'use gpu';
    const near = std.select(0, 1 / std.length(corner.near), fadingIn(fade));
    const held = std.select(0, near, kept);
    const tree = treeFace(corner.shade);
    return Seen({ color: d.vec4f(near, held, std.select(0, near, tree), std.select(0, held, tree)) });
  };
  /** The coverage test's mark for a fragment of `region`: 1 in the channel of its place among each four */
  const markOf = (region: number) => {
    'use gpu';
    const place = region % 4;
    return Seen({
      color: d.vec4f(d.f32(place === 0), d.f32(place === 1), d.f32(place === 2), d.f32(place === 3)),
    });
  };

  return {
    levelsAt,
    volumeDropped,
    ringDropped,

    probes: {
      nearestRing: (corner: d.Infer<typeof Corner>) => {
        'use gpu';
        return nearestOf(corner, ringFade(corner), !ringDropped(corner));
      },
      nearestHandover: (corner: d.Infer<typeof Corner>) => {
        'use gpu';
        return nearestOf(corner, volumeFade(corner), !volumeDropped(corner));
      },
      ringMark: (corner: d.Infer<typeof Corner>) => {
        'use gpu';
        return markOf(regionOf(corner.shade));
      },
      handoverMark: () => {
        'use gpu';
        return markOf(0);
      },
    },
  };
}
