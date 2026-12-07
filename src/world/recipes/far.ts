import { Kind } from '../cells.ts';
import { type Built, endInside, firstInside, type V3 } from './builder.ts';
import { LAYER_REACHES } from './schema.ts';

const FAR_BOXES = 4;

/** Preserve isolated crown masses in every far ring. Group the remaining clusters by their nearest centre */
export const farBoxesOf = (clusters: Built['clusters']) => {
  const apart = clusters.filter((cluster) => cluster.apart);
  const leaves = clusters.filter((cluster) => !cluster.apart);
  const gap = (a: V3, b: V3) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

  // Even when isolated masses use the whole budget, the remaining leaves still need one box
  const gathered = Math.min(Math.max(FAR_BOXES - apart.length, 1), leaves.length);
  const middles: V3[] = gathered > 0 ? [leaves[0]!.centre] : [];
  const nearest = (at: V3) => Math.min(...middles.map((middle) => gap(middle, at)));
  while (middles.length < gathered) {
    const farthest = leaves.reduce((best, cluster) => (nearest(cluster.centre) > nearest(best.centre) ? cluster : best));
    middles.push(farthest.centre);
  }

  let groups: Built['clusters'][] = [];
  for (let round = 0; round < 8; round++) {
    groups = middles.map(() => []);
    for (const cluster of leaves) {
      const index = middles.reduce((best, middle, k) => (gap(middle, cluster.centre) < gap(middles[best]!, cluster.centre) ? k : best), 0);
      groups[index]!.push(cluster);
    }

    for (const [n, group] of groups.entries()) {
      if (group.length === 0) continue;
      middles[n] = [0, 1, 2].map((axis) => group.reduce((sum, cluster) => sum + cluster.centre[axis]!, 0) / group.length) as V3;
    }
  }

  const around = (group: Built['clusters']) => {
    const low = [0, 1, 2].map((k) => Math.min(...group.map((cluster) => cluster.centre[k]! - cluster.half[k]!)));
    const high = [0, 1, 2].map((k) => Math.max(...group.map((cluster) => cluster.centre[k]! + cluster.half[k]!)));
    return {
      centre: low.map((v, k) => (v + high[k]!) / 2) as V3,
      half: low.map((v, k) => (high[k]! - v) / 2) as V3,
      box: false,
      kind: group[0]!.kind,
    };
  };
  const kept = apart.map((cluster) => around([cluster]));
  return {
    near: [...kept, ...groups.filter((group) => group.length).map(around)],
    farthest: leaves.length ? [...kept, around(leaves)] : kept,
  };
};

export const MASS_REACH = [0.95, 0.8, 0.95] as const;
export type Box = { low: V3; high: V3 };
const reaching = (centre: V3, half: V3, reach: readonly number[]): Box => ({
  low: centre.map((v, k) => v - half[k]! * reach[k]!) as V3,
  high: centre.map((v, k) => v + half[k]! * reach[k]!) as V3,
});
const massOf = (cluster: Built['clusters'][number]) => reaching(cluster.centre, cluster.half, cluster.box ? [1, 1, 1] : MASS_REACH);
export const layersOf = (cluster: Built['clusters'][number], reaches: readonly (readonly number[])[]) =>
  cluster.box ? [reaching(cluster.centre, cluster.half, [1, 1, 1])] : reaches.map((reach) => reaching(cluster.centre, cluster.half, reach));

/** Palm frond boxes support the next box along the frond */
export interface Mass {
  boxes: Box[];
  chained: boolean;
}

/** Leaf masses in order from the volume to the coarsest ring, snapped by cell centre */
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
