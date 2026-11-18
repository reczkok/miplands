import { HEIGHT_MASK, VOLUME } from '../src/cells.ts';
import { LEVEL } from '../src/land.ts';
import { LEVELS, MARGIN, SPAN, WATERS } from '../src/terrain.ts';
import type { stage } from './shoot.ts';

type Shot = Awaited<ReturnType<typeof stage>>;

/** Each level's water words and where its map stood when they were read. */
export async function wordsOf(shot: Shot) {
  const { terrain } = shot.loam;
  return { waters: (await terrain.maps.read()).slice(WATERS), origins: terrain.origins.map((origin) => [origin.x, origin.y]) };
}

/**
 * The cells of each level's map whose water word is wrong:
 * - over the window, those that say dry, or put the surface within half a cell of the cell's bed,
 *   where the window holds more than a cell of water over them;
 * - past it, given the words `was` read before an edit, those that said sea there and no longer
 *   hold water within a tenth of a cell of the sea's level, the sea's or a tile's own, though
 *   their bed lies more than a cell under it.
 *
 * Returns how many there are, and a line on each level with some of them.
 */
export async function farFaults(shot: Shot, was?: Awaited<ReturnType<typeof wordsOf>>) {
  const { terrain, fluid } = shot.loam;
  const [cells, maps] = await Promise.all([fluid.cells.read().then((all) => all.columns), terrain.maps.read()]);
  const waters = maps.slice(WATERS);
  const window = [terrain.origins[0]!.x + MARGIN, terrain.origins[0]!.y + MARGIN];
  const depth = new Float32Array(VOLUME * VOLUME);
  for (const cell of cells) {
    const [lx, lz] = [cell.owner.x - window[0]!, cell.owner.y - window[1]!];
    if (lx >= 0 && lz >= 0 && lx < VOLUME && lz < VOLUME) depth[lz * VOLUME + lx] = cell.water;
  }
  const lines: string[] = [];
  let all = 0;
  const examples: string[] = [];
  for (let level = 0; level < LEVELS; level++) {
    const side = 1 << level;
    const origin = terrain.origins[level]!;
    const same = was && was.origins[level]![0] === origin.x && was.origins[level]![1] === origin.y;
    let [faults, checked] = [0, 0];
    for (let cz = 0; cz < SPAN; cz++) {
      for (let cx = 0; cx < SPAN; cx++) {
        const at = (level * SPAN + cz) * SPAN + cx;
        const word = waters[at]!;
        const bed = maps[at]! & HEIGHT_MASK;
        const surface = (word >>> 10) / 1024;
        const [wx, wz] = [origin.x + cx * side - window[0]!, origin.y + cz * side - window[1]!];
        let mean = NaN;
        if (wx >= 0 && wz >= 0 && wx + side <= VOLUME && wz + side <= VOLUME) {
          let sum = 0;
          for (let z = 0; z < side; z++) for (let x = 0; x < side; x++) sum += depth[(wz + z) * VOLUME + wx + x]!;
          mean = sum / (side * side);
          if (mean <= 1) continue;
          checked++;
          if ((word & 3) !== 0 && surface - bed >= 0.5) continue;
        } else {
          if (!same || (was.waters[at]! & 3) !== 1 || bed >= LEVEL - 1) continue;
          checked++;
          if ((word & 3) === 1 || ((word & 3) === 2 && surface >= LEVEL - 0.1)) continue;
        }
        faults++;
        if (examples.length < 12) {
          const [x, z] = [window[0]! + wx, window[1]! + wz];
          const held = Number.isNaN(mean) ? 'past the window' : `window depth ${mean.toFixed(2)}`;
          examples.push(`    level ${level} at ${x}, ${z}: kind ${word & 3}, share ${((word >>> 2) & 0xff) / 255}, surface ${surface.toFixed(2)}, bed ${bed}, ${held}, tile slot ${terrain.poolOf(Math.floor(x / 16), Math.floor(z / 16))}`);
        }
      }
    }
    lines.push(`level ${level} ${faults}/${checked}`);
    all += faults;
  }
  return { faults: all, text: [lines.join(', '), ...examples].join('\n') };
}
