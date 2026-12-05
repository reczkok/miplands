import { CUBE } from '../src/render/clouds.ts';

/** Whether a column of the field holds cloud, wind ignored. */
export function full(masks: readonly number[], x: number, z: number) {
  const size = Math.sqrt(masks.length);
  return masks[(Math.floor(z / CUBE) & (size - 1)) * size + (Math.floor(x / CUBE) & (size - 1))]! !== 0;
}

/** The middles of the thickest clusters of columns within `reach` cells of `near`, thickest first, wind ignored. */
export function heaps(masks: readonly number[], [nx, nz]: readonly [number, number], reach = 1200) {
  const size = Math.sqrt(masks.length);
  const thick = (i: number, k: number) => {
    const mask = masks[(k & (size - 1)) * size + (i & (size - 1))]!;
    return mask === 0 ? 0 : 32 - Math.clz32(mask) - (31 - Math.clz32(mask & -mask));
  };
  const [cx, cz] = [Math.floor(nx / CUBE), Math.floor(nz / CUBE)];
  const span = Math.ceil(reach / CUBE);
  const found: { score: number; x: number; z: number }[] = [];
  for (let k = cz - span; k <= cz + span; k += 2) {
    for (let i = cx - span; i <= cx + span; i += 2) {
      if ((i - cx) ** 2 + (k - cz) ** 2 > span * span) continue;
      let score = 0;
      for (let dk = -3; dk <= 3; dk++) for (let di = -3; di <= 3; di++) score += thick(i + di, k + dk);
      found.push({ score, x: (i + 0.5) * CUBE, z: (k + 0.5) * CUBE });
    }
  }
  return found.sort((a, b) => b.score - a.score);
}
