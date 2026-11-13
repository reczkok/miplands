import { it } from 'vitest';
import { savePng, stage } from './shoot.ts';

const SPAN = 256;
const COLORS: Record<number, [number, number, number]> = {
  1: [110, 80, 55],
  2: [125, 125, 140],
  3: [215, 195, 140],
  4: [70, 150, 50],
  7: [35, 100, 40],
  8: [240, 240, 250],
  9: [25, 80, 45],
  10: [80, 120, 40],
  11: [150, 70, 30],
  13: [45, 40, 45],
  14: [175, 85, 50],
};

/** A map of the land from above, one level a picture, north up: for choosing where to stand. */
it('maps the land', async () => {
  const shot = await stage(64, 64);
  const { loam } = shot;
  const [cx, cz] = (process.env.AT ?? '0,0').split(',').map(Number) as [number, number];
  loam.player.position.splice(0, 3, cx, 100, cz);
  await shot.run(2);
  const maps = await loam.terrain.maps.read();
  for (const level of [0, 4, 6]) {
    const heights = Array.from(maps.slice(level * SPAN * SPAN, (level + 1) * SPAN * SPAN), (c: number) => c & 0x1ff).sort((a, b) => a - b);
    console.log(`level ${level}: heights ${[0, 0.5, 0.9, 0.99, 1].map((f) => heights[Math.min(heights.length - 1, Math.floor(f * heights.length))]).join(' / ')}`);
  }
  for (const level of (process.env.LEVELS ?? '6,4,2').split(',').map(Number)) {
    const scale = 3;
    const pixels = new Uint8Array(SPAN * SPAN * scale * scale * 4);
    for (let z = 0; z < SPAN; z++) {
      for (let x = 0; x < SPAN; x++) {
        const at = (level * SPAN + z) * SPAN + x;
        const column = maps[at]!;
        const height = column & 0x1ff;
        const west = maps[at - (x > 0 ? 1 : 0)]! & 0x1ff;
        const north = maps[at - (z > 0 ? SPAN : 0)]! & 0x1ff;
        let [r, g, b] = COLORS[(column >> 9) & 0xf] ?? [255, 0, 255];
        if ((column >>> 18) & 7) [r, g, b] = [30, 90, 40];
        let shade = 0.45 + height / 400 + ((height - west) + (height - north)) * (0.12 / (1 << level)) * 4;
        if (height < 40) {
          [r, g, b] = [40, 110, 150];
          shade = 0.5 + height / 80;
        }
        for (let sy = 0; sy < scale; sy++) {
          for (let sx = 0; sx < scale; sx++) {
            const to = ((z * scale + sy) * SPAN * scale + x * scale + sx) * 4;
            pixels[to] = Math.min(255, r * shade);
            pixels[to + 1] = Math.min(255, g * shade);
            pixels[to + 2] = Math.min(255, b * shade);
            pixels[to + 3] = 255;
          }
        }
      }
    }
    savePng(`map-${level}`, SPAN * scale, SPAN * scale, pixels);
  }
  shot.destroy();
});
