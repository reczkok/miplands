import { writeFileSync } from 'node:fs';
import { it } from 'vitest';
import { depthsOf, outputPath, place, savePng, stage } from '../shoot.ts';

/**
 * From high over steep wooded land, looking steeply down, the land shows no sky through it:
 * every pixel under the horizon that sees past all land is a hole. For each view in `VIEWS`
 * (`x,z,lift,yaw,pitch` joined by `;`), counts them over `FRAMES` frames, saves the worst frame
 * whole and with its holes in magenta into `OUT`, and lists the counts in `holes.txt`. `SHOW=levels`
 * tints each level, `SHOW=finer` or `SHOW=coarser` lets one level alone fill each band two levels trade.
 */
const [WIDTH, HEIGHT] = (process.env.SIZE ?? '1280,720').split(',').map(Number) as [number, number];
const OUT = process.env.OUT ?? 'steepholes';
const FRAMES = Number(process.env.FRAMES ?? 8);
const HOUR = Number(process.env.HOUR ?? 15);
const SHOW = process.env.SHOW;
const VIEWS = (process.env.VIEWS ?? '0,-4000,2500,0,-1.1;2600,-6200,3000,-0.6,-1.1;3983,-6400,3500,0,-1.0;-2000,-3000,4500,1,-1.2')
  .split(';')
  .map((v) => v.split(',').map(Number) as [number, number, number, number, number]);

it('shows no sky through the land from high over steep woods', async () => {
  const shot = await stage(WIDTH, HEIGHT);
  const { scene, root } = shot;
  const lines: string[] = [];
  if (SHOW === 'levels') scene.toggleLevels();
  else if (SHOW === 'finer' || SHOW === 'coarser') scene.showBands(SHOW);
  try {
    for (const [i, [x, z, lift, yaw, pitch]] of VIEWS.entries()) {
      await place(shot, { name: `steep-${i}`, hour: HOUR, at: [x, z], lift, yaw, pitch });
      const texture = root.unwrap(scene.screen.textures.depth);
      const { width, height } = scene.screen.regions.depth;
      let worst = { count: -1, frame: 0, holes: new Uint8Array(), pixels: new Uint8Array() };
      const counts: number[] = [];
      for (let n = 0; n < FRAMES; n++) {
        await shot.run(1);
        const depths = await depthsOf(root, texture);
        const holes = new Uint8Array(width * height);
        let count = 0;
        for (let y = 0; y < height; y++) {
          for (let x = 0; x < width; x++) {
            if (depths[y * texture.width + x]! > 0) continue;
            holes[y * width + x] = 1;
            count++;
          }
        }
        counts.push(count);
        if (count > worst.count) worst = { count, frame: n, holes, pixels: await shot.pixels() };
      }
      const name = `${OUT}/view-${i}`;
      savePng(name, WIDTH, HEIGHT, worst.pixels);
      const marked = worst.pixels.slice();
      for (let y = 0; y < HEIGHT; y++) {
        for (let x = 0; x < WIDTH; x++) {
          if (!worst.holes[Math.floor((y * height) / HEIGHT) * width + Math.floor((x * width) / WIDTH)]) continue;
          marked.set([255, 0, 255, 255], (y * WIDTH + x) * 4);
        }
      }
      savePng(`${name}-holes`, WIDTH, HEIGHT, marked);
      const [px, py, pz] = scene.player.position;
      lines.push(
        `view ${i} (${x},${z} lift ${lift} yaw ${yaw} pitch ${pitch}, eye ${px!.toFixed(0)},${py!.toFixed(0)},${pz!.toFixed(0)}): sky pixels per frame ${counts.join(' ')}, worst frame ${worst.frame}`,
      );
    }
  } finally {
    shot.destroy();
  }
  writeFileSync(outputPath(`${OUT}/holes.txt`), lines.join('\n') + '\n');
}, 1_800_000);
