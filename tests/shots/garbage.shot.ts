import { writeFileSync } from 'node:fs';
import type { HeapProfiler } from 'node:inspector';
import { Session } from 'node:inspector/promises';
import { expect, it, onTestFinished } from 'vitest';
import { QUALITY } from '../../src/app/scene.ts';
import { towards } from '../../src/render/sky.ts';
import type { View } from '../../src/app/views.ts';
import { outputPath, place, stage } from '../shoot.ts';

const FRAMES = 600;
const SAMPLE_INTERVAL = 8192;
const sun = towards(15.5);
const views: View[] = [
  { name: 'wood-still', hour: 15.5, at: [3643, -2894], yaw: Math.atan2(-sun.x, -sun.z), pitch: 0.08 },
  { name: 'walk', hour: 12, at: [3833, -2736], yaw: Math.PI },
  { name: 'fast', hour: 17.3, at: [3670, -2894], height: 74, yaw: 0.85, pitch: -0.15 },
];

type Allocation = { bytes: number; stack: string[] };

function allocations(root: HeapProfiler.SamplingHeapProfileNode) {
  const sites: Allocation[] = [];
  function visit(node: HeapProfiler.SamplingHeapProfileNode, callers: string[]) {
    const { functionName, url, lineNumber } = node.callFrame;
    const site = `${functionName || '<anonymous>'}${url ? ` ${url}:${lineNumber + 1}` : ''}`;
    const stack = [site, ...callers];
    if (node.selfSize > 0) sites.push({ bytes: node.selfSize, stack });
    for (const child of node.children) visit(child, stack);
  }
  visit(root, []);
  return sites.sort((a, b) => b.bytes - a.bytes);
}

// Run with the shots project so the scene goes through the same shader transform as the game
for (const view of views) {
  it(`samples JS allocations in ${view.name}`, async () => {
    const shot = await stage(2560, 1440, { ...QUALITY.medium, seeded: true });
    onTestFinished(shot.destroy);
    await place(shot, { ...view, wait: 3 });
    const { scene } = shot;
    const { player } = scene;
    scene.freezeHour();
    let swam = false;
    if (view.name === 'walk') {
      player.toggleFlying();
      player.keys.add('KeyW');
      const update = player.update;
      player.update = (dt) => {
        update(dt);
        swam ||= player.swimming;
      };
    } else if (view.name === 'fast') {
      player.position[1] = 330;
      player.keys.add('KeyW').add('AltLeft');
      player.setPace(1);
      await shot.run(18);
    }
    await shot.run(120);
    const start = [...player.position];
    const adopted = scene.blocks.adopted;
    const session = new Session();
    session.connect();
    const sampling = {
      samplingInterval: SAMPLE_INTERVAL,
      // Keep samples from short-lived and promoted objects even after V8 collects them
      includeObjectsCollectedByMinorGC: true,
      includeObjectsCollectedByMajorGC: true,
    };
    try {
      await session.post('HeapProfiler.startSampling', sampling);
      await shot.run(FRAMES);
      const { profile } = await session.post('HeapProfiler.stopSampling');
      const sites = allocations(profile.head);
      const bytesPerFrame = sites.reduce((sum, site) => sum + site.bytes, 0) / FRAMES;
      const end = [...player.position];
      const volumeAdoptions = scene.blocks.adopted - adopted;
      const { width, height } = scene.screen.regions.depth;
      const path = outputPath(`garbage/${view.name}.json`);
      writeFileSync(
        path,
        JSON.stringify({ frames: FRAMES, sampling, width, height, start, end, volumeAdoptions, bytesPerFrame, sites }, null, 2),
      );
      console.log(`${view.name}: ${Math.round(bytesPerFrame)} B/frame (${path})`);
      const distance = Math.hypot(end[0] - start[0], end[2] - start[2]);
      if (view.name === 'walk') {
        expect(swam).toBe(false);
        expect(distance).toBeCloseTo(45, 1);
      }
      if (view.name === 'fast') expect(distance).toBeGreaterThan(4000);
      if (process.env.GARBAGE_SHOTS === '1') await shot.shoot(`garbage/${view.name}`);
    } finally {
      session.disconnect();
    }
  });
}
