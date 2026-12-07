import type { Blocks } from '../src/world/blocks.ts';
import type { Command, Scene, Verb } from '../src/app/scene.ts';
import type { Act, Aimed, Done, Given, Session, Stance } from '../src/app/session.ts';

type Row = Record<Session['fields'][number], number>;

/** What a replay drives: the scene, and a frame run at the time so far, which then moves on by `dt`. */
export interface Driver {
  scene: Scene;
  run(dt: number): Promise<void>;
}

/** The recorded frames, each as its fields by name. */
export function rowsOf(session: Session): Row[] {
  const width = session.fields.length;
  return Array.from(
    { length: session.frames },
    (_, n) => Object.fromEntries(session.fields.map((field, k) => [field, session.path[n * width + k]!])) as Row,
  );
}

/** Puts the view and the player where a record was made. */
function standAt(scene: Scene, done: Stance) {
  scene.player.position.splice(0, 3, ...done.player.position);
  scene.player.face(done.player.yaw, done.player.pitch);
  if (done.player.flying !== scene.player.flying) scene.player.toggleFlying();
  if (done.selected !== scene.selected) scene.select(done.selected);
}

/** The hour `REPLAY_HOUR` holds every frame at, in place of the recorded one, if given. */
const HELD_HOUR = process.env.REPLAY_HOUR ? Number(process.env.REPLAY_HOUR) : undefined;

/** Puts the view and the player where a recorded frame had them. */
function standOn(scene: Scene, row: Row) {
  scene.player.position.splice(0, 3, row.playerX, row.playerY, row.playerZ);
  scene.player.face(row.playerYaw, row.playerPitch);
  if (!!row.flying !== scene.player.flying) scene.player.toggleFlying();
  scene.day.hour = HELD_HOUR ?? row.hour;
}

/** The verbs of the acts on the world older files hold, resolved at the aim they were done at. */
const VERBS: Partial<Record<Aimed, Verb>> = {
  dig: 'dig',
  place: 'place',
  throwCharge: 'throw',
  setCharge: 'set',
  throwBig: 'big',
  spring: 'spring',
};

/** The command an older file's act on the world gave, from its recorded aim and tick; nothing for an act, or one the land refuses. */
function commandOf(scene: Scene, done: Done): Command | undefined {
  const act = done.act as Aimed;
  if (act === 'brush') return { command: 'tick', tick: done.brush! };
  if (act === 'lift' || act === 'undo' || act === 'redo') return { command: act };
  const verb = VERBS[act];
  return verb && scene.command(verb, done.aim);
}

/** Does a record as the page did, from where it was made: a command as it was resolved, never aimed again. */
function perform(scene: Scene, done: Done | Given) {
  standAt(scene, done);
  const label = `${'command' in done ? done.command : done.act} at ${done.time.toFixed(2)} s`;
  if ('command' in done) return (scene.apply(done), label);
  if (done.act in VERBS || done.act === 'brush' || done.act === 'lift' || done.act === 'undo' || done.act === 'redo') {
    const command = commandOf(scene, done);
    if (command) scene.apply(command);
    return command ? label : `${label}, refused`;
  }
  switch (done.act as Act) {
    case 'select':
      scene.select(done.kind!);
      break;
    case 'skip':
      scene.day.skip();
      break;
    case 'toggleFlying':
      // The frames carry the flying themselves
      if (!done.recorded) scene.player.toggleFlying();
      break;
    case 'toggleBrushes':
      scene.brushes.toggle();
      break;
    default:
      scene[done.act as Exclude<Act, 'select' | 'skip' | 'toggleFlying' | 'toggleBrushes'>]();
  }
  return label;
}

/**
 * Replays a session: the acts done before the recording, in order and as far apart in time as
 * they were, at 60 frames a second, and waits the same time after the last of them. Then it
 * runs each recorded frame with its own dt and player pose, and applies the acts that followed it.
 * `each` sees each recorded frame once it ran, with its seconds since the recording began, and
 * `ticks` each frame run before the recording, with its seconds. It stops at `until` seconds, if given.
 */
export async function replay(
  driver: Driver,
  session: Session,
  each?: (row: Row, seconds: number, index: number) => Promise<void> | void,
  ticks?: (seconds: number) => Promise<void> | void,
  until = Infinity,
) {
  const { scene } = driver;
  const rows = rowsOf(session);
  const acts = [...session.acts].sort((a, b) => a.time - b.time);
  const before = acts.filter((done) => !done.recorded);
  const during = acts.filter((done) => done.recorded);
  const notes: string[] = [];
  const first = rows[0]?.time ?? session.start.time;
  // The time between the acts before the recording and from the last of them to the recording is kept
  let clock = before[0]?.time ?? first;
  let next = 0;
  if (rows[0]) standOn(scene, rows[0]);
  while ((next < before.length || clock + 1 / 60 < first) && clock - session.start.time < until) {
    while (next < before.length && before[next]!.time <= clock) notes.push(perform(scene, before[next++]!));
    await driver.run(1 / 60);
    clock += 1 / 60;
    await ticks?.(clock - session.start.time);
  }
  next = 0;
  for (let n = 0; n < rows.length; n++) {
    const row = rows[n]!;
    if (row.time - session.start.time >= until) break;
    standOn(scene, row);
    await driver.run(rows[n + 1]?.dt ?? 1 / 60);
    await each?.(row, row.time - session.start.time, n);
    while (next < during.length && during[next]!.time <= row.time) notes.push(perform(scene, during[next++]!));
  }
  return notes;
}

/** A hash of the brick store: each tile's opening and bricks, by place, as laid. */
export function storeHash(bricks: Blocks['bricks']) {
  let hash = 0x811c9dc5;
  const mix = (value: number) => (hash = Math.imul(hash ^ value, 0x01000193) >>> 0);
  for (const key of [...bricks.tiles.keys()].sort((a, b) => a - b)) {
    const tile = bricks.tiles.get(key)!;
    mix(key);
    for (const height of tile.open ?? []) mix(height);
    tile.bricks.forEach((brick, by) => {
      if (!brick) return;
      mix(by);
      mix(brick.width);
      for (const rule of brick.palette) mix(rule);
      for (const word of brick.words) mix(word);
    });
  }
  return hash.toString(16).padStart(8, '0');
}
