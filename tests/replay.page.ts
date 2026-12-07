import type { Session } from '../src/app/session.ts';
import { replay } from './replay.ts';

// Replays a session on the page, loaded with `?dev` and the session's own query: the host's
// frames stop and the replay runs the loop itself, each recorded frame at its own dt. Frames at
// `at` seconds into the recording go as PNGs to `sink`; the notes land on `window.replayed`.

export async function start(file: string, at: number[], sink: string, tag: string) {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const w = window as any;
  const stage = w.miplands;
  const { root, loop, surface } = stage;
  const session = (await (await fetch(file)).json()) as Session;
  const canvas = document.querySelector('canvas')!;
  const due = [...at];
  const grabs: Promise<unknown>[] = [];
  // Each frame is copied out in the task that drew it, before the canvas lets its picture go
  const held = document.createElement('canvas');
  const grab = (name: string) => {
    const shot = document.createElement('canvas');
    shot.width = held.width;
    shot.height = held.height;
    shot.getContext('2d')!.drawImage(held, 0, 0);
    grabs.push(
      new Promise<Blob>((done) => shot.toBlob((blob) => done(blob!), 'image/png'))
        .then(
          (blob) =>
            new Promise<string>((done) => {
              const reader = new FileReader();
              reader.addEventListener('load', () => done(String(reader.result)));
              reader.readAsDataURL(blob);
            }),
        )
        .then((body) => fetch(`${sink}${tag}-${name}.png`, { method: 'POST', body })),
    );
  };
  surface.pause();
  let seconds = loop.seconds as number;
  const driver = {
    scene: stage.scene,
    async run(dt: number) {
      loop.run(seconds);
      if (due.length) {
        [held.width, held.height] = [canvas.width, canvas.height];
        held.getContext('2d')!.drawImage(canvas, 0, 0);
      }
      seconds += dt;
      await root.device.queue.onSubmittedWorkDone();
    },
  };
  const began = performance.now();
  const log: string[] = [];
  const notes = await replay(driver, session, (_, time) => {
    const index = due.findIndex((t) => time >= t - 1e-4);
    if (index < 0) return;
    grab(`${due[index]}s`);
    log.push(`grab ${due[index]} s at ${time.toFixed(3)} s into the recording`);
    due.splice(index, 1);
  });
  await Promise.all(grabs);
  notes.push(...log);
  notes.push(`replayed ${session.frames} frames in ${((performance.now() - began) / 1000).toFixed(1)} s`);
  surface.resume?.();
  w.replayed = notes;
  return notes;
}
