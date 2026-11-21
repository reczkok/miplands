/** Texels along a stored leaf tile's side, so it rides as a layer of the blocks' patterns. */
const TILE = 128;
/**
 * The leaf tile as drawn, one cell's face of a leaf block, wrapping at its sides: tones from dark
 * `a` to light `d`, and `.` a hole through it.
 */
const ART = [
  '.dc.dcbbc.....dc',
  'dcbbcbbdcb...dcb',
  'abba.bacbb...cbb',
  '.badc...badc...a',
  '..bbcd...dcbb.dc',
  '.abbcbb..cbbadcb',
  'a.a..bba..ba.cbb',
  '....dca........a',
  '...dcbb.....cd..',
  'd..cbba..dc.cbbc',
  'bb..ba...cbbcbba',
  'bba.......bba.a.',
  '.a..dc...dc.cd..',
  '.dcdcbb.dcbbcbb.',
  '.cbcbba.cbba.bba',
  '..bbbac..ba...a.',
] as const;
/** The leaf tile's pixels along its side, one cell's face. */
export const PIXELS = ART.length;
const TONES: Record<string, number> = { a: 0.55, b: 0.75, c: 0.95, d: 1.15 };
/** The tone a hole takes once it has closed: the crown's depth that showed through it. */
const DEPTH = 0.45;
/** The largest tone red holds, as a share of 1. */
export const BRIGHTEST = 1.25;

/**
 * Stores the leaf tile: red its tone over `BRIGHTEST`, a closed hole's for a hole; green 0 on a
 * leaf, and on a hole when it closes as its leaves fade out, from just over 0 to 1, the holes
 * nearest a leaf first, so they shrink rather than blink.
 */
export function leafTile() {
  const holes: { index: number; near: number }[] = [];
  for (let y = 0; y < PIXELS; y++) {
    for (let x = 0; x < PIXELS; x++) {
      if (ART[y]![x] !== '.') continue;
      let near = Infinity;
      for (let v = 0; v < PIXELS; v++) {
        for (let u = 0; u < PIXELS; u++) {
          if (ART[v]![u] === '.') continue;
          const dx = Math.min(Math.abs(u - x), PIXELS - Math.abs(u - x));
          const dy = Math.min(Math.abs(v - y), PIXELS - Math.abs(v - y));
          near = Math.min(near, Math.hypot(dx, dy));
        }
      }
      // Ties close in a scattered order, by the golden ratio over the texel's place
      const index = y * PIXELS + x;
      holes.push({ index, near: near + ((index * 0.618034) % 1) * 0.5 });
    }
  }
  holes.sort((a, b) => a.near - b.near);
  const closes = new Uint8Array(PIXELS * PIXELS);
  for (const [n, hole] of holes.entries()) closes[hole.index] = Math.round(((n + 1) / holes.length) * 255);
  const pixels = new Uint8Array(TILE * TILE * 4);
  const scale = TILE / PIXELS;
  for (let y = 0; y < TILE; y++) {
    for (let x = 0; x < TILE; x++) {
      const [u, v] = [Math.floor(x / scale), Math.floor(y / scale)];
      const at = (y * TILE + x) * 4;
      pixels[at] = Math.round(((TONES[ART[v]![u]!] ?? DEPTH) / BRIGHTEST) * 255);
      pixels[at + 1] = closes[v * PIXELS + u]!;
      pixels[at + 2] = 255;
      pixels[at + 3] = 255;
    }
  }
  return { width: TILE, height: TILE, pixels };
}
