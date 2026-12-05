import { Kind } from '../cells.ts';
import { type Built, endInside, firstInside, type V3 } from './builder.ts';
import { LAYER_REACHES } from './schema.ts';

/**
 * A crown's leaves as the far rings draw them: each cluster as one box of its mass, a world tree's
 * clusters gathered into a few far boxes, and every view's leaf masses snapped to whole cells.
 */

/** A world tree's leaves past the finest ring stand in this many boxes. */
const FAR_BOXES = 4;

/**
 * A world tree's clusters gathered into `FAR_BOXES` boxes for the far rings: each cluster kept
 * `apart` in a box of its own, the rest each round the clusters nearest one of their middles, which
 * start at clusters far apart and move to their clusters' middles. Then the farthest rings' boxes:
 * those kept apart again, and one round the rest.
 */
export const farBoxesOf = (clusters: Built['clusters']) => {
  const apart = clusters.filter((cluster) => cluster.apart);
  const leaves = clusters.filter((cluster) => !cluster.apart);
  const gap = (a: V3, b: V3) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
  // The boxes the clusters kept apart leave, and at least one while any cluster is left to gather,
  // so every cluster finds a middle even where those kept apart take every box
  const gathered = Math.min(Math.max(FAR_BOXES - apart.length, 1), leaves.length);
  const middles: V3[] = gathered > 0 ? [leaves[0]!.centre] : [];
  const nearest = (at: V3) => Math.min(...middles.map((middle) => gap(middle, at)));
  while (middles.length < gathered) middles.push(leaves.reduce((best, cluster) => (nearest(cluster.centre) > nearest(best.centre) ? cluster : best)).centre);
  let groups: Built['clusters'][] = [];
  for (let round = 0; round < 8; round++) {
    groups = middles.map(() => []);
    for (const cluster of leaves) groups[middles.reduce((best, middle, k) => (gap(middle, cluster.centre) < gap(middles[best]!, cluster.centre) ? k : best), 0)]!.push(cluster);
    for (const [n, group] of groups.entries()) if (group.length) middles[n] = [0, 1, 2].map((k) => group.reduce((sum, cluster) => sum + cluster.centre[k]!, 0) / group.length) as V3;
  }
  const around = (group: Built['clusters']) => {
    const low = [0, 1, 2].map((k) => Math.min(...group.map((cluster) => cluster.centre[k]! - cluster.half[k]!)));
    const high = [0, 1, 2].map((k) => Math.max(...group.map((cluster) => cluster.centre[k]! + cluster.half[k]!)));
    return { centre: low.map((v, k) => (v + high[k]!) / 2) as V3, half: low.map((v, k) => (high[k]! - v) / 2) as V3, box: false, kind: group[0]!.kind };
  };
  const kept = apart.map((cluster) => around([cluster]));
  return { near: [...kept, ...groups.filter((group) => group.length).map(around)], farthest: [...kept, ...[leaves].filter((rest) => rest.length).map(around)] };
};

/** A box from `low` to `high`, a leaf box as a ring draws it. */
export type Box = { low: V3; high: V3 };
/** The box round `centre` reaching `half` scaled by `reach` each way. */
const reaching = (centre: V3, half: V3, reach: readonly number[]): Box => ({
  low: centre.map((v, k) => v - half[k]! * reach[k]!) as V3,
  high: centre.map((v, k) => v + half[k]! * reach[k]!) as V3,
});
/** How far a blob reaches past the finest ring, each way, in its half sizes: one box of its whole mass. */
export const MASS_REACH = [0.95, 0.8, 0.95] as const;
/** The box a ring past the finest draws for `cluster`. */
export const massOf = (cluster: Built['clusters'][number]) => reaching(cluster.centre, cluster.half, cluster.box ? [1, 1, 1] : MASS_REACH);
/** The boxes of `cluster` a blob's layers `reaches` draw. */
export const layersOf = (cluster: Built['clusters'][number], reaches: readonly (readonly number[])[]) =>
  cluster.box ? [reaching(cluster.centre, cluster.half, [1, 1, 1])] : reaches.map((reach) => reaching(cluster.centre, cluster.half, reach));

/**
 * A leaf mass as one view draws it: its boxes, each the cells whose middles it holds. A palm's
 * frond leaves, `chained`, are the frond itself, laid along it, each held by the one before it.
 */
export interface Mass {
  boxes: Box[];
  chained: boolean;
}

/**
 * A tree's leaf masses as each view draws them: near, all of a blob's layers; in the finest ring a
 * world tree's blob's wide base and tall core; past it one box for each cluster; then a world
 * tree's far boxes.
 */
export const massesOf = (built: Built, far: ReturnType<typeof farBoxesOf>) => {
  const snapped = ({ low, high }: Box): Box => ({ low: low.map(firstInside) as V3, high: high.map(endInside) as V3 });
  const of = (clusters: Built['clusters'], boxes: (cluster: Built['clusters'][number]) => Box[]): Mass[] =>
    clusters.map((cluster) => ({ boxes: boxes(cluster).map(snapped), chained: cluster.kind === Kind.frond }));
  const whole = (clusters: Built['clusters']) => of(clusters.length ? clusters : built.clusters, (cluster) => [massOf(cluster)]);
  return [
    of(built.clusters, (cluster) => layersOf(cluster, LAYER_REACHES)),
    of(built.clusters, (cluster) => layersOf(cluster, [LAYER_REACHES[0], LAYER_REACHES[2]])),
    whole(built.clusters),
    whole(far.near),
    whole(far.farthest),
  ];
};
