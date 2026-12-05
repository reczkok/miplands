import { frames } from '@typegpu/kit';
import { offscreenSurface, recordingRoot } from '@typegpu/kit/testing';
import { expect, it } from 'vitest';
import { Kind, STOREYS, VOLUME } from '../src/world/cells.ts';
import { createScene } from '../src/app/scene.ts';
import { settled } from '../src/app/rows.ts';
import { BRUSH_NAMES } from '../src/tools/tools.ts';

it('uses nothing Safari 27.2 cannot compile: no compare-exchange, no lone vec3f uniform', async () => {
  const { root } = recordingRoot();
  const codes: string[] = [];
  const createShaderModule = root.device.createShaderModule.bind(root.device);
  root.device.createShaderModule = (descriptor) => {
    codes.push(descriptor.code);
    return createShaderModule(descriptor);
  };
  const surface = offscreenSurface(root, { width: 64, height: 36, format: 'bgra8unorm' });
  const scene = await createScene(root, surface);
  await settled(scene.rows);
  const loop = frames.create(root, (frame) => scene.frame(frame));
  let frame = 0;
  const run = (count: number) => {
    for (let n = 0; n < count; n++) loop.run(frame++ / 60);
  };
  run(30);
  // Each brush's ghost, built over a floor of stone under the eye, as the recording root reads nothing back
  const { player, blocks, brushes } = scene;
  const [x, , z] = player.position.map(Math.floor) as [number, number, number];
  blocks.adopt(new Uint8Array(VOLUME * VOLUME * STOREYS).fill(Kind.stone, 0, VOLUME * VOLUME * 20), x - VOLUME / 2, 0, z - VOLUME / 2);
  player.update = () => {};
  player.position.splice(0, 3, x + 0.5, 40, z + 0.5);
  player.face(0, -Math.PI / 2 + 0.01);
  brushes.toggle();
  for (const name of BRUSH_NAMES) {
    brushes.choose(name);
    run(3);
  }

  expect(codes.length).toBeGreaterThan(100);
  expect(codes.filter((code) => code.includes('atomicCompareExchangeWeak'))).toEqual([]);
  expect(codes.flatMap((code) => code.match(/var<uniform> \w+: vec3f;/g) ?? [])).toEqual([]);
  loop.destroy();
  scene.destroy();
  surface.destroy();
  root.destroy();
});
