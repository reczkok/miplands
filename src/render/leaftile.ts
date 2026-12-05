import { d } from 'typegpu';
import ink from '../../art/bracken/props/ink.json';

/** Texels along a stored leaf tile's side, so it rides as a layer of the blocks' patterns. */
const TILE = 128;
/** Density at which the two-block crown spray’s holes begin to close. */
export const CROWN_CLOSING_TEXELS = 16;

// The reserved crown layer carries four independent paintings. A crown spray spans two
// blocks in both directions, while a tuft and a pebble each occupy one complete picture.
export function brackenPropTile() {
  const pixels = new Uint8Array(TILE * TILE * 4);
  const crownHeight = [0, 63, 90, 123, 163, 198];
  const bladeHeight = [0, 48, 82, 128, 181, 223];
  const stoneHeight = [0, 52, 85, 126, 166, 207];
  for (let y = 0; y < TILE; y++) {
    for (let x = 0; x < TILE; x++) {
      const at = 4 * (y * TILE + x);
      const leaf = parseInt(ink.crown[y >> 1]![x >> 1]!, 36);
      pixels[at] = leaf > 5 ? 72 : crownHeight[leaf]!;
      pixels[at + 1] = leaf > 5 ? ink.closing[leaf - 5]! : 0;
      pixels[at + 2] = bladeHeight[Number(ink.blades[y >> 2]![x >> 2])]!;
      pixels[at + 3] = stoneHeight[Number(ink.pebble[y >> 2]![x >> 2])]!;
    }
  }
  return pixels;
}

/** Pack the flower's silhouette, petal folds and eye in the foliage atlas for upload. */
export function flowerInk(picture: Uint8Array, side: number) {
  const pixels = picture.slice();
  const steps = [0, 84, 137, 105, 151, 188, 226, 255];
  for (let y = 0; y < side; y++) {
    const row = ink.flower[Math.floor(y * ink.flower.length / side)]!;
    for (let x = 0; x < side; x++) {
      pixels[(y * side + x) * 4 + 3] = steps[Number(row[Math.floor(x * row.length / side)])]!;
    }
  }
  return pixels;
}

export function pigment(name: keyof typeof ink.pigments) {
  const [r, g, b] = ink.pigments[name].map(v => {
    const channel = v / 255;
    return channel <= 0.04045 ? channel / 12.92 : ((channel + 0.055) / 1.055) ** 2.4;
  });
  return d.vec3f(r!, g!, b!);
}
