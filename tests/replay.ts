import type { Loam } from '../src/scene.ts';
import type { Done, Session } from '../src/session.ts';

type Row = Record<Session['fields'][number], number>;

/** What a replay drives: the scene, and a frame run at the time so far, which then moves on by `dt`. */
export interface Driver {
  loam: Loam;
  run(dt: number): Promise<void>;
}

/** The recorded frames, each as its fields by name. */
export function rowsOf(session: Session): Row[] {
  const width = session.fields.length;
  return Array.from({ length: session.frames }, (_, n) => Object.fromEntries(session.fields.map((field, k) => [field, session.path[n * width + k]!])) as Row);
}

/** Puts the view and the player where an act was done from. */
function standAt(loam: Loam, done: Done) {
  loam.player.position.splice(0, 3, ...done.player.position);
  loam.player.face(done.player.yaw, done.player.pitch);
  if (done.player.flying !== loam.player.flying) loam.player.toggleFlying();
  if (done.selected !== loam.selected) loam.select(done.selected);
}

/** Puts the view and the player where a recorded frame had them. */
function standOn(loam: Loam, row: Row) {
  loam.player.position.splice(0, 3, row.playerX, row.playerY, row.playerZ);
  loam.player.face(row.playerYaw, row.playerPitch);
  if (!!row.flying !== loam.player.flying) loam.player.toggleFlying();
  loam.day.hour = row.hour;
}

/** Does an act as the page did, from where it was done; says how its aim compares with the recorded one. */
function perform(loam: Loam, done: Done) {
  standAt(loam, done);
  const { aim } = loam.player;
  const same = aim.found === done.aim.found && aim.x === done.aim.x && aim.y === done.aim.y && aim.z === done.aim.z;
  switch (done.act) {
    case 'select':
      loam.select(done.kind!);
      break;
    case 'skip':
      loam.day.skip();
      break;
    case 'toggleFlying':
      // The frames carry the flying themselves
      if (!done.recorded) loam.player.toggleFlying();
      break;
    case 'toggleBrushes':
      loam.brushes.toggle();
      break;
    case 'brush':
      loam.brushes.apply(done.brush!);
      break;
    case 'lift':
    case 'undo':
    case 'redo':
      loam.brushes[done.act]();
      break;
    default:
      loam[done.act]();
  }
  return `${done.act} at ${done.time.toFixed(2)} s${same ? '' : `, aim ${aim.found ? `${aim.x},${aim.y},${aim.z}` : 'none'} against ${done.aim.found ? `${done.aim.x},${done.aim.y},${done.aim.z}` : 'none'}`}`;
}

/**
 * Replays a session: the acts done before the recording, in order and as far apart in time as
 * they were, at 60 frames a second, and waits the same time after the last of them. Then it
 * runs each recorded frame with its own dt and player pose, and applies the acts that followed it.
 * `each` sees each recorded frame once it ran, with its seconds since the recording began.
 */
export async function replay(driver: Driver, session: Session, each?: (row: Row, seconds: number, index: number) => Promise<void> | void) {
  const { loam } = driver;
  const rows = rowsOf(session);
  const acts = [...session.acts].sort((a, b) => a.time - b.time);
  const before = acts.filter((done) => !done.recorded);
  const during = acts.filter((done) => done.recorded);
  const notes: string[] = [];
  const first = rows[0]?.time ?? session.start.time;
  // The time between the acts before the recording and from the last of them to the recording is kept
  let clock = before[0]?.time ?? first;
  let next = 0;
  if (rows[0]) standOn(loam, rows[0]);
  while (next < before.length || clock + 1 / 60 < first) {
    while (next < before.length && before[next]!.time <= clock) notes.push(perform(loam, before[next++]!));
    await driver.run(1 / 60);
    clock += 1 / 60;
  }
  next = 0;
  for (let n = 0; n < rows.length; n++) {
    const row = rows[n]!;
    standOn(loam, row);
    await driver.run(rows[n + 1]?.dt ?? 1 / 60);
    await each?.(row, row.time - session.start.time, n);
    while (next < during.length && during[next]!.time <= row.time) notes.push(perform(loam, during[next++]!));
  }
  return notes;
}
