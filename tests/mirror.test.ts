import { frames } from '@typegpu/kit';
import { recordingRoot } from '@typegpu/kit/testing';
import { expect, it, onTestFinished, vi } from 'vitest';
import * as editorOf from '../src/terrain/editor.ts';
import * as terrainOf from '../src/terrain/terrain.ts';
import * as blocksOf from '../src/world/blocks.ts';
import { STOREYS, VOLUME } from '../src/world/cells.ts';

const VOLUME_BUFFER_BYTES = 16 + VOLUME * VOLUME * STOREYS;

/**
 * Sets up a terrain + editor on a recording root whose mirror staging buffers reject `failCount`
 * consecutive `mapAsync` calls before succeeding.
 */
function setupMirror(failCount: number, onMirrorFailure?: (error: unknown) => void) {
  const { root } = recordingRoot();
  const device = root.device as GPUDevice;
  const createBuffer = device.createBuffer.bind(device);
  let mapCalls = 0;
  Object.assign(device, {
    createBuffer(descriptor: GPUBufferDescriptor) {
      const buffer = createBuffer(descriptor);
      if ((descriptor.usage & GPUBufferUsage.MAP_READ) !== 0 && descriptor.size === VOLUME_BUFFER_BYTES) {
        const origMap = buffer.mapAsync.bind(buffer);
        buffer.mapAsync = (mode: GPUMapModeFlags, offset?: number, size?: number) => {
          mapCalls++;
          if (mapCalls <= failCount) return Promise.reject(new Error(`map failed #${mapCalls}`));
          return origMap(mode, offset, size);
        };
      }
      return buffer;
    },
  });

  let terrain!: terrainOf.Terrain;
  const blocks = blocksOf.create(
    (x, z) => terrain.landAt(x, z),
    (draft) => terrain.water.reserveEdit(draft),
  );
  terrain = terrainOf.create(
    root,
    (editing) => editorOf.create(root, blocks, editing, { onMirrorFailure }),
    undefined,
    { onMirrorFailure },
  );
  const setVoxels = vi.spyOn(terrain.water.admissions, 'setVoxels');
  const loop = frames.create(root, (frame) => {
    terrain.record(frame, 3850.5, 60, -2735.5);
  });
  let time = 0;
  const step = async () => {
    loop.run((time += 1 / 60));
    await Promise.resolve();
    await Promise.resolve();
    await Promise.resolve();
  };
  onTestFinished(() => {
    loop.destroy();
    terrain.destroy();
    root.destroy();
  });
  return { terrain, blocks, setVoxels, step, maps: () => mapCalls };
}

it('retries automatically on stationary frames after a rejected initial mapAsync and adopts', async () => {
  const onFailure = vi.fn();
  const { terrain, blocks, setVoxels, step, maps } = setupMirror(1, onFailure);

  // Frame 0 shifts the volume and rejects its first mapAsync
  await step();
  expect(blocks.ready).toBe(false);
  expect(maps()).toBe(1);

  // Frame 1 is stationary (shifted === false), retries automatically, and succeeds
  await step();
  expect(maps()).toBe(2);

  // Frame 2 adopts the succeeded copy and passes generated voxels to water admissions
  await step();
  expect(blocks.ready).toBe(true);
  expect(setVoxels).toHaveBeenCalledTimes(1);
  expect(terrain.mirrorError).toBeUndefined();
  expect(onFailure).not.toHaveBeenCalled();
});

it('exhausts retries cleanly after 4 total map attempts and reports mirror failure', async () => {
  const onFailure = vi.fn();
  const { terrain, blocks, step, maps } = setupMirror(Infinity, onFailure);

  for (let n = 0; n < 8; n++) await step();

  expect(blocks.ready).toBe(false);
  expect(maps()).toBe(4);
  expect(onFailure).toHaveBeenCalledTimes(1);
  expect(terrain.mirrorError).toBeInstanceOf(Error);
  expect((terrain.mirrorError as Error).message).toBe('map failed #4');
});

it('does not fire onInitialError when destroyed before adopting', async () => {
  const { root } = recordingRoot();
  const device = root.device as GPUDevice;
  const createBuffer = device.createBuffer.bind(device);
  Object.assign(device, {
    createBuffer(descriptor: GPUBufferDescriptor) {
      const buffer = createBuffer(descriptor);
      if ((descriptor.usage & GPUBufferUsage.MAP_READ) !== 0 && descriptor.size === VOLUME_BUFFER_BYTES) {
        // Hold mapAsync pending until destroy() unmaps it
        buffer.mapAsync = () => new Promise(() => {});
      }
      return buffer;
    },
  });
  const onFailure = vi.fn();
  let terrain!: terrainOf.Terrain;
  const blocks = blocksOf.create(
    (x, z) => terrain.landAt(x, z),
    (draft) => terrain.water.reserveEdit(draft),
  );
  terrain = terrainOf.create(
    root,
    (editing) => editorOf.create(root, blocks, editing, { onMirrorFailure: onFailure }),
    undefined,
    { onMirrorFailure: onFailure },
  );
  const loop = frames.create(root, (frame) => {
    terrain.record(frame, 3850.5, 60, -2735.5);
  });
  loop.run(1 / 60);
  loop.destroy();
  terrain.destroy();
  await Promise.resolve();
  await Promise.resolve();
  root.destroy();

  expect(onFailure).not.toHaveBeenCalled();
  expect(terrain.mirrorError).toBeUndefined();
});

it('times out a permanently hung initial mapAsync cleanly within 80 frames', async () => {
  const { root } = recordingRoot();
  const device = root.device as GPUDevice;
  const createBuffer = device.createBuffer.bind(device);
  let mapCalls = 0;
  Object.assign(device, {
    createBuffer(descriptor: GPUBufferDescriptor) {
      const buffer = createBuffer(descriptor);
      if ((descriptor.usage & GPUBufferUsage.MAP_READ) !== 0 && descriptor.size === VOLUME_BUFFER_BYTES) {
        buffer.mapAsync = () => {
          mapCalls++;
          return new Promise(() => {});
        };
      }
      return buffer;
    },
  });
  const onFailure = vi.fn();
  let terrain!: terrainOf.Terrain;
  const blocks = blocksOf.create(
    (x, z) => terrain.landAt(x, z),
    (draft) => terrain.water.reserveEdit(draft),
  );
  terrain = terrainOf.create(
    root,
    (editing) => editorOf.create(root, blocks, editing, { onMirrorFailure: onFailure }),
    undefined,
    { onMirrorFailure: onFailure },
  );
  const loop = frames.create(root, (frame) => {
    terrain.record(frame, 3850.5, 60, -2735.5);
  });
  onTestFinished(() => {
    loop.destroy();
    terrain.destroy();
    root.destroy();
  });

  let time = 0;
  for (let n = 0; n < 80; n++) {
    loop.run((time += 1 / 60));
    await Promise.resolve();
    await Promise.resolve();
  }

  expect(blocks.ready).toBe(false);
  // 2 staging buffers wedge on attempts 1 and 2; subsequent attempts time out cleanly after bounded retries
  expect(mapCalls).toBe(2);
  expect(onFailure).toHaveBeenCalledTimes(1);
  expect(terrain.mirrorError).toBeInstanceOf(Error);
  expect((terrain.mirrorError as Error).message).toMatch(/timed out/i);
});

it('regenerates pure terrain BEFORE mirror copy AND BEFORE editor.apply on a stationary retry', async () => {
  const { root } = recordingRoot();
  const device = root.device as GPUDevice;
  const createBuffer = device.createBuffer.bind(device);
  const mirrorBuffers = new Set<GPUBuffer>();
  let mapCalls = 0;
  Object.assign(device, {
    createBuffer(descriptor: GPUBufferDescriptor) {
      const buffer = createBuffer(descriptor);
      if ((descriptor.usage & GPUBufferUsage.MAP_READ) !== 0 && descriptor.size === VOLUME_BUFFER_BYTES) {
        mirrorBuffers.add(buffer);
        const origMap = buffer.mapAsync.bind(buffer);
        buffer.mapAsync = (mode: GPUMapModeFlags, offset?: number, size?: number) => {
          mapCalls++;
          if (mapCalls === 1) return Promise.reject(new Error('first map rejected'));
          return origMap(mode, offset, size);
        };
      }
      return buffer;
    },
  });

  const events: string[] = [];
  let recordingEvents = false;
  const origCreateEncoder = device.createCommandEncoder.bind(device);
  Object.assign(device, {
    createCommandEncoder(descriptor?: GPUCommandEncoderDescriptor) {
      const encoder = origCreateEncoder(descriptor);
      const origBeginCompute = encoder.beginComputePass.bind(encoder);
      const origCopyBuffer = encoder.copyBufferToBuffer.bind(encoder);
      encoder.beginComputePass = (desc?: GPUComputePassDescriptor) => {
        if (recordingEvents) events.push('beginComputePass');
        const pass = origBeginCompute(desc);
        const origDispatch = pass.dispatchWorkgroups.bind(pass);
        const origEnd = pass.end.bind(pass);
        pass.dispatchWorkgroups = (x: number, y?: number, z?: number) => {
          if (recordingEvents) events.push(`dispatch(${x},${y ?? 1},${z ?? 1})`);
          return origDispatch(x, y, z);
        };
        pass.end = () => {
          if (recordingEvents) events.push('endComputePass');
          return origEnd();
        };
        return pass;
      };
      encoder.copyBufferToBuffer = ((...args: unknown[]) => {
        if (recordingEvents) {
          const dst = args.length >= 4 ? args[2] : args[1];
          events.push(mirrorBuffers.has(dst as GPUBuffer) ? 'copyToMirror' : 'copyOther');
        }
        return (origCopyBuffer as (...a: unknown[]) => void)(...args);
      }) as GPUCommandEncoder['copyBufferToBuffer'];
      return encoder;
    },
  });

  let terrain!: terrainOf.Terrain;
  const blocks = blocksOf.create(
    (x, z) => terrain.landAt(x, z),
    (draft) => terrain.water.reserveEdit(draft),
  );
  terrain = terrainOf.create(root, (editing) => editorOf.create(root, blocks, editing));
  const loop = frames.create(root, (frame) => {
    terrain.record(frame, 3850.5, 60, -2735.5);
  });
  onTestFinished(() => {
    loop.destroy();
    terrain.destroy();
    root.destroy();
  });

  // Frame 0: initial shift + rejected mapAsync
  loop.run(1 / 60);
  await Promise.resolve();
  await Promise.resolve();
  await Promise.resolve();
  expect(mapCalls).toBe(1);
  expect(blocks.ready).toBe(false);

  // Frame 1: stationary retry must regenerate pure volume, copy to mirror, then run post-copy pass (editor.apply / raiseGrounds)
  recordingEvents = true;
  loop.run(2 / 60);
  recordingEvents = false;
  await Promise.resolve();
  await Promise.resolve();
  await Promise.resolve();

  const copyAt = events.indexOf('copyToMirror');
  expect(copyAt).toBeGreaterThan(0);
  // Volume generation dispatch (VOLUME/16 = 8, VOLUME/8 = 16, STOREYS/8 = 8) happens in compute pass BEFORE mirror copy
  const genAt = events.indexOf(`dispatch(${VOLUME / 16},${VOLUME / 8},${STOREYS / 8})`);
  expect(genAt).toBeGreaterThanOrEqual(0);
  expect(genAt).toBeLessThan(copyAt);
  // A second compute pass runs AFTER mirror copy (for editor.apply + raiseGrounds + shelter)
  const postPassAt = events.indexOf('beginComputePass', copyAt);
  expect(postPassAt).toBeGreaterThan(copyAt);
  const postDispatchAt = events.findIndex((e, idx) => idx > postPassAt && e.startsWith('dispatch('));
  expect(postDispatchAt).toBeGreaterThan(postPassAt);

  // Frame 2: adopts the clean copy
  loop.run(3 / 60);
  expect(blocks.ready).toBe(true);
});
