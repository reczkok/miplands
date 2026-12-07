import { frames } from '@typegpu/kit';
import { offscreenSurface, recordingRoot } from '@typegpu/kit/testing';
import { expect, it, onTestFinished, vi } from 'vitest';
import { isGpuLoss, row, settled, watch, type Rows } from '../src/app/rows.ts';
import { createScene } from '../src/app/scene.ts';
import { Kind, STOREYS, VOLUME } from '../src/world/cells.ts';

/** A scene whose compiles of pipelines labelled `failing` reject, with what it tells the player and what its rows stop. */
async function failingScene(failing: string) {
  const { root } = recordingRoot();
  const device = root.device as GPUDevice;
  for (const name of ['createComputePipelineAsync', 'createRenderPipelineAsync'] as const) {
    const create = (device[name] as (descriptor: GPUPipelineDescriptorBase) => Promise<unknown>).bind(device);
    Object.assign(device, {
      [name]: (descriptor: GPUPipelineDescriptorBase) =>
        descriptor.label === failing ? Promise.reject(new Error(`${failing} failed`)) : create(descriptor),
    });
  }
  const surface = offscreenSurface(root, { width: 64, height: 36, format: 'bgra8unorm' });
  const tell = vi.fn();
  const scene = await createScene(root, surface, { tell });
  const stop = vi.fn();
  const lose = vi.fn();
  watch(scene.rows, { stop, lose });
  await settled(scene.rows);
  const loop = frames.create(root, (frame) => scene.frame(frame));
  onTestFinished(() => {
    loop.destroy();
    scene.destroy();
    surface.destroy();
    root.destroy();
  });
  let seconds = 0;
  const run = (count: number) => {
    for (let n = 0; n < count; n++) loop.run((seconds += 1 / 60));
  };
  return { scene, run, tell, stop, lose };
}

it('plays on without heavy effects that failed to compile, and digs', async () => {
  const { scene, run, tell, stop, lose } = await failingScene('Mushroom');
  expect([scene.rows.heavy.now.state, scene.rows.edits.now.state]).toEqual(['failed', 'ready']);
  run(4);
  scene.use('dig');
  scene.use('big');
  run(4);
  expect(tell).not.toHaveBeenCalledWith('The land is still getting ready');
  expect([stop.mock.calls.length, lose.mock.calls.length]).toEqual([0, 0]);
});

it('stops the session when laying edits fails to compile', async () => {
  const { scene, run, stop, lose } = await failingScene('derive');
  expect(scene.rows.edits.now.state).toBe('failed');
  expect(stop).toHaveBeenCalledExactlyOnceWith(new Error('derive failed'), scene.rows.edits);
  expect(lose).not.toHaveBeenCalled();
  run(2);
});

it('fails only the optional row on standalone GPUPipelineError internal while routing genuine losses to lose', async () => {
  class FakeGPUPipelineError extends Error {
    readonly reason: string;
    constructor(message: string, { reason }: { reason: string }) {
      super(message);
      this.reason = reason;
    }
  }
  vi.stubGlobal('GPUPipelineError', FakeGPUPipelineError);
  onTestFinished(() => {
    vi.unstubAllGlobals();
  });

  const makeRows = (): Rows => ({
    edits: row('edits', { required: true }),
    tiles: row('tiles'),
    far: row('far'),
    heavy: row('heavy'),
    preview: row('preview'),
    fill: row('fill'),
    leaves: row('leaves'),
    gi: row('gi'),
  });

  const standalone = new FakeGPUPipelineError('driver rejected pipeline', { reason: 'internal' });
  expect(isGpuLoss(standalone)).toBe(false);

  const healthy = makeRows();
  const stop = vi.fn();
  const lose = vi.fn();
  watch(healthy, { stop, lose });
  await healthy.heavy.start(() => Promise.reject(standalone));
  await Promise.resolve();
  expect(healthy.heavy.now).toEqual({ state: 'failed', error: standalone });
  expect([stop.mock.calls.length, lose.mock.calls.length]).toEqual([0, 0]);

  const instanceGone = new FakeGPUPipelineError('A valid external Instance reference no longer exists', { reason: 'internal' });
  const deviceLost = new Error('The GPU device was lost: gone');
  expect(isGpuLoss(instanceGone)).toBe(true);
  expect(isGpuLoss(deviceLost)).toBe(true);

  const lost = makeRows();
  const lostStop = vi.fn();
  const lostLose = vi.fn();
  watch(lost, { stop: lostStop, lose: lostLose });
  await lost.heavy.start(() => Promise.reject(instanceGone));
  await Promise.resolve();
  expect(lost.heavy.now.state).toBe('compiling');
  expect(lostStop).not.toHaveBeenCalled();
  expect(lostLose).toHaveBeenCalledExactlyOnceWith(instanceGone);
});

it('normalizes synchronous throws in Row.start() to a failed state', async () => {
  const target = row('sync');
  const boom = new Error('sync boom');
  await target.start(() => {
    throw boom;
  });
  expect(target.now).toEqual({ state: 'failed', error: boom });
  expect(await target.settled).toEqual({ state: 'failed', error: boom });
});

it('decouples preview failure from fill readiness and vice versa', async () => {
  const previewFailed = await failingScene('brush ring');
  expect(previewFailed.scene.rows.preview.now.state).toBe('failed');
  expect(previewFailed.scene.rows.fill.now.state).toBe('ready');
  expect([previewFailed.stop.mock.calls.length, previewFailed.lose.mock.calls.length]).toEqual([0, 0]);

  const fillFailed = await failingScene('mark');
  expect(fillFailed.scene.rows.fill.now.state).toBe('failed');
  expect(fillFailed.scene.rows.preview.now.state).toBe('ready');
  expect([fillFailed.stop.mock.calls.length, fillFailed.lose.mock.calls.length]).toEqual([0, 0]);
  const accepted = fillFailed.scene.brushes.apply({
    brush: 'fill',
    target: { x: 0, y: 10, z: 0, nx: 0, ny: 1, nz: 0 },
    radius: 6,
    strength: 1,
    inverse: false,
    kind: 1,
  });
  expect(accepted).toBe(false);
  expect(fillFailed.tell).toHaveBeenCalledWith('Fill is unavailable on this graphics session');

  // Failing `rows.fill` must NOT disable Sphere/Water/Level/Grade brush ghosts while `rows.preview` is ready
  const { player, blocks, brushes } = fillFailed.scene;
  const [x, , z] = player.position.map(Math.floor) as [number, number, number];
  blocks.adopt(new Uint8Array(VOLUME * VOLUME * STOREYS).fill(Kind.stone, 0, VOLUME * VOLUME * 20), x - VOLUME / 2, 0, z - VOLUME / 2);
  player.update = () => {};
  player.position.splice(0, 3, x + 0.5, 40, z + 0.5);
  player.face(0, -Math.PI / 2 + 0.01);
  brushes.toggle();
  brushes.choose('sphere');
  fillFailed.run(3);
  expect(brushes.target.found).toBe(true);
  expect(brushes.ghostShows).toBe(true);
  expect(brushes.plan).toBeDefined();
});
