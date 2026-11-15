/** Texels along a leaf tile's side: one tile to a cell. */
export const TILE = 128;
/** Layers of leaves, deepest first: how many leaves each holds, and their tone and rank. */
const LAYERS = [
  { count: 14, tone: [0.25, 0.42], rank: [0.25, 0.45], long: [0.3, 0.36] },
  { count: 12, tone: [0.5, 0.68], rank: [0.5, 0.7], long: [0.33, 0.4] },
  { count: 10, tone: [0.82, 1], rank: [0.75, 1], long: [0.38, 0.45] },
] as const;
/** How far, in tiles, a texel's leaf centre may lie from it, as blue and alpha hold it. */
export const SPAN = 0.25;
/** Cells a leaf tile spans on the far crowns, so their leaves are the sprays' size where they hand over. */
export const FAR = 1.5;

/**
 * Paints the leaf tile: a few dozen pointed leaves with a midrib in overlapping layers, darker
 * under lighter, wrapping at its sides so it tiles. Red is the rank of the leaf a texel shows, 0
 * where none does, so a cut at a higher rank keeps only the upper leaves; green its tone, how high
 * in the layers it lies; blue and alpha where its leaf's middle lies from it, `SPAN` tiles at
 * most either way about 0.5, so a card can keep or drop each leaf whole.
 */
export function leafTile() {
  let seed = 7;
  const random = () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const pixels = new Uint8Array(TILE * TILE * 4);
  for (const layer of LAYERS) {
    const shift = [random(), random()];
    for (let n = 0; n < layer.count; n++) {
      // Spread over a jittered grid, so no band of the tile goes bare
      const rows = Math.round(Math.sqrt(layer.count));
      const columns = Math.ceil(layer.count / rows);
      const row = Math.floor(n / columns);
      const cx = shift[0] + ((n % columns) + 0.5 * (row & 1) + 0.2 + 0.6 * random()) / columns;
      const cy = shift[1] + (row + 0.2 + 0.6 * random()) / rows;
      // Leaves hang roughly down the tile, each turned a little its own way
      const turn = Math.PI / 2 + (random() - 0.5) * 2.2;
      const long = layer.long[0] + (layer.long[1] - layer.long[0]) * random();
      const wide = long * (0.45 + 0.1 * random());
      const tone = layer.tone[0] + (layer.tone[1] - layer.tone[0]) * random();
      const rank = layer.rank[0] + (layer.rank[1] - layer.rank[0]) * random();
      const [ax, ay] = [Math.cos(turn), Math.sin(turn)];
      const reach = Math.ceil(long * 0.5 * TILE) + 1;
      for (let py = -reach; py <= reach; py++) {
        for (let px = -reach; px <= reach; px++) {
          const x = px / TILE;
          const y = py / TILE;
          const along = (x * ax + y * ay) / long + 0.5;
          if (along <= 0 || along >= 1) continue;
          const across = (y * ax - x * ay) / wide;
          // A pointed oval, widest a little below its middle
          const edge = Math.pow(Math.sin(Math.PI * Math.pow(along, 0.85)), 0.75) * 0.5;
          if (Math.abs(across) >= edge) continue;
          const rib = Math.abs(across) < 0.04 ? 0.82 : 1;
          const tx = (((Math.round(cx * TILE) + px) % TILE) + TILE) % TILE;
          const ty = (((Math.round(cy * TILE) + py) % TILE) + TILE) % TILE;
          const at = (ty * TILE + tx) * 4;
          pixels[at] = Math.round(rank * 255);
          pixels[at + 1] = Math.min(255, Math.round(tone * rib * (0.9 + 0.2 * along) * 255));
          pixels[at + 2] = Math.max(0, Math.min(255, Math.round((0.5 - (0.5 * x) / SPAN) * 255)));
          pixels[at + 3] = Math.max(0, Math.min(255, Math.round((0.5 - (0.5 * y) / SPAN) * 255)));
        }
      }
    }
  }
  return { width: TILE, height: TILE, pixels };
}
