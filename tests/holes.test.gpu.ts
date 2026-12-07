import { expect, it } from 'vitest';
import { mat4 } from 'wgpu-matrix';
import { VIEWS } from '../src/app/views.ts';
import { depthsOf, place, stage } from './shoot.ts';

type Shot = Awaited<ReturnType<typeof stage>>;
const view = (name: string) => VIEWS.find((v) => v.name === name)!;

/**
 * Over the woods and in fast flight over them, the rings list every face they want: a ring past
 * its part of the list drops faces, the walls first, and the land shows holes.
 */
it('loses no face in any ring over the woods or flying fast over them', async () => {
  const shot = await stage(640, 360);
  const { scene } = shot;
  const lost = (name: string) => ({ name, lost: scene.stats().lost });
  const found = [];
  for (const name of ['ridges', 'forest']) {
    await place(shot, view(name));
    await shot.run(4);
    found.push(lost(name));
  }
  // The player's own fast flight, as the perf bench flies it: ten times flight's speed
  await place(shot, { name: 'fast', hour: 17.3, at: [3670, -2894], lift: 30, yaw: 0.85, pitch: -0.15 });
  scene.player.keys.add('KeyW');
  scene.player.keys.add('AltLeft');
  scene.player.setPace(1);
  await shot.run(18);
  const most = scene.stats().lost.map(() => 0);
  for (let n = 0; n < 360; n++) {
    await shot.run(1);
    scene.stats().lost.forEach((count, region) => (most[region] = Math.max(most[region]!, count)));
  }
  found.push({ name: 'fast flight', lost: most });
  shot.destroy();
  for (const { name, lost } of found) expect(lost, `${name}: faces lost by region, ${lost.join(' ')}`).toEqual(lost.map(() => 0));
}, 600_000);

const [WIDTH, HEIGHT] = [1280, 720];
/** A crack's sides lie nearer than this, in cells. */
const NEAR = 1500;

/**
 * How many pixels see far past the surfaces on both sides of them, one or two pixels apart along
 * a row or a column: cracks through the land, from the depth and the matrices that drew it.
 */
async function cracksIn(shot: Shot, drawn: { view: Float32Array; projection: Float32Array }) {
  const { scene, root } = shot;
  const texture = root.unwrap(scene.screen.textures.depth);
  const { width, height } = scene.screen.regions.depth;
  const depths = await depthsOf(root, texture);
  const inverse = mat4.inverse(mat4.multiply(drawn.projection, drawn.view));
  const eye = mat4.inverse(drawn.view);
  const distances = new Float64Array(width * height);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const depth = depths[y * texture.width + x]!;
      if (!(depth > 0)) {
        distances[y * width + x] = Infinity;
        continue;
      }
      const [nx, ny] = [((x + 0.5) / width) * 2 - 1, 1 - ((y + 0.5) / height) * 2];
      const w = inverse[3]! * nx + inverse[7]! * ny + inverse[11]! * depth + inverse[15]!;
      let sum = 0;
      for (let c = 0; c < 3; c++)
        sum += ((inverse[c]! * nx + inverse[4 + c]! * ny + inverse[8 + c]! * depth + inverse[12 + c]!) / w - eye[12 + c]!) ** 2;
      distances[y * width + x] = Math.sqrt(sum);
    }
  }
  const past = (d: number, a: number, b: number) => Math.max(a, b) < NEAR && d > Math.max(a, b) * 1.5 + 4;
  let count = 0;
  for (let y = 2; y < height - 2; y++) {
    for (let x = 2; x < width - 2; x++) {
      const at = y * width + x;
      const [d, l, r, u, b] = [at, at - 1, at + 1, at - width, at + width].map((i) => distances[i]!) as [
        number,
        number,
        number,
        number,
        number,
      ];
      const [r2, b2] = [distances[at + 2]!, distances[at + 2 * width]!];
      if (past(d, l, r) || past(d, u, b) || (past(d, l, r2) && past(r, l, r2)) || (past(d, u, b2) && past(b, u, b2))) count++;
    }
  }
  return count;
}

/**
 * Far forests stand as the land's own raised columns, whose tops and walls meet as the land's do:
 * from high over the ranges at dusk the land shows no crack along their steps.
 */
it('draws the far forests’ steps whole', async () => {
  const shot = await stage(WIDTH, HEIGHT);
  const { scene } = shot;
  let drawn = { view: mat4.identity() as Float32Array, projection: mat4.identity() as Float32Array };
  const write = scene.view.write.bind(scene.view);
  scene.view.write = (v, p) => {
    drawn = { view: mat4.clone(v) as Float32Array, projection: mat4.clone(p) as Float32Array };
    write(v, p);
  };
  const found: Record<string, number> = {};
  for (const name of ['ridges', 'dusk-lakes']) {
    await place(shot, view(name));
    await shot.run(4);
    found[name] = await cracksIn(shot, drawn);
  }
  shot.destroy();
  // Unbroken land leaves a few pixels where a far ridge's sliver lies between nearer ones
  for (const [name, count] of Object.entries(found)) expect(count, `${name}: crack pixels`).toBeLessThan(30);
}, 300_000);
