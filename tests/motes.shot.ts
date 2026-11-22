import { spawn } from "node:child_process";
import { writeFileSync } from "node:fs";
import { it, vi } from "vitest";
import { Kind, SEA } from "../src/cells.ts";
import * as motesOf from "../src/motes.ts";
import { QUALITY, SPAWN } from "../src/scene.ts";
import { outputPath, pixelsOf, savePng, stage } from "./shoot.ts";

/**
 * Films the motes from the player's eye on dawn.node into shots/generated/motes/: landings,
 * a glide's slide and a fall into the lake; a tall waterfall near and from afar; and a star
 * striking land and water. `MOTES=off` silences them for the matching clip before;
 * `PARTS=landing,falls,strike` picks the parts. `COST=1` times each at its worst view instead, at
 * 2560×1440, to run under a time hold with and without `MOTES=off`.
 */
const OFF = process.env.MOTES === "off";
const TAG = OFF ? "before" : "after";
const PARTS = (process.env.PARTS ?? "landing,falls,strike").split(",");
const COST = process.env.COST === "1";

type V3 = [number, number, number];

if (OFF) {
  vi.spyOn(motesOf, "create").mockImplementation(() => ({
    drawings: [],
    landed() {},
    tookOff() {},
    slid() {},
    splash() {},
    fall() {},
    strike() {},
    rumble() {},
    record() {},
    initAsync: async () => [undefined],
    destroy() {},
  }));
}

/** A stage near spawn and the moves the films and the timings share. */
async function rig(width: number, height: number, frameTiming?: (began: number, recorded: number, completed: number) => void) {
  const shot = await stage(width, height, { ...QUALITY.medium, light: true, aim: false, frameTiming });
  const { loam } = shot;
  const { player, blocks, terrain, day, fluid } = loam;
  let recording: ReturnType<typeof spawn> | undefined;

  const frames = async (count: number, dt = 1 / 30) => {
    for (let n = 0; n < count; n++) {
      await shot.run(1, dt);
      if (recording) recording.stdin!.write(await pixelsOf(shot.root, shot.surface.texture));
    }
  };
  const until = async (done: () => boolean, most: number) => {
    for (let n = 0; n < most && !done(); n++) await frames(1);
    return done();
  };
  const lookAt = (target: readonly number[]) => {
    const eye = player.eye;
    const [dx, dy, dz] = [target[0]! - eye[0], target[1]! - eye[1], target[2]! - eye[2]];
    player.face(Math.atan2(-dx, -dz), Math.atan2(dy, Math.hypot(dx, dz)));
  };
  const groundAt = (x: number, z: number) => (blocks.holds(Math.floor(x), Math.floor(z)) ? blocks.ground(Math.floor(x), Math.floor(z)) : (terrain.heightAt(x, z) ?? 0));
  const hoverAt = async (eye: readonly number[]) => {
    if (!player.flying) player.toggleFlying();
    const put = () => player.position.splice(0, 3, eye[0]!, eye[1]! - (player.eye[1] - player.position[1]), eye[2]!);
    put();
    const [x, z] = [Math.floor(eye[0]!), Math.floor(eye[2]!)];
    await until(() => blocks.ready && blocks.holds(x, z) && blocks.ground(x, z) > 0, 400);
    await frames(20);
    put();
  };
  /** Drops the player from flight where it hovers, then waits for it to come down on land or water. */
  const drop = async (most: number) => {
    if (player.flying) player.toggleFlying();
    await until(() => !player.grounded, 15);
    return until(() => player.grounded || player.swimming, most);
  };
  const tap = async (key: string) => {
    player.keys.add(key);
    await frames(1);
    player.keys.delete(key);
  };
  const settle = async (count = 12) => {
    loam.settle();
    await frames(count, 1 / 60);
  };
  const [sx, , sz] = SPAWN.position;
  /** The nearest column of the lake by spawn at least `out` cells from its shore, by the land's maps. */
  const lake = (out = 6): [number, number] | undefined => {
    const deep = (x: number, z: number) => (terrain.landAt(x, z) ?? SEA) < SEA - 2;
    for (let r = 0; r <= 200; r += 4) {
      for (let a = 0; a < 64; a++) {
        const [x, z] = [Math.round(sx + Math.cos((a / 64) * Math.PI * 2) * r), Math.round(sz + Math.sin((a / 64) * Math.PI * 2) * r)];
        if ([[0, 0], [out, 0], [-out, 0], [0, out], [0, -out]].every(([dx, dz]) => deep(x + dx!, z + dz!))) return [x, z];
      }
    }
    return undefined;
  };
  /** The open turf east of spawn, where the landings are filmed. */
  const turf = [Math.floor(sx) + 12, Math.floor(sz) + 6] as const;
  /** Builds a twenty-cell cliff with a spring pouring off its edge into the lake, and returns the fall's foot. */
  const cliff = async (): Promise<V3> => {
    const [x, z] = [Math.floor(sx) + 30, Math.floor(sz) - 30];
    await hoverAt([x, groundAt(x, z) + 40, z + 40]);
    let floor = 0;
    for (let dz = -6; dz < 18; dz++) for (let dx = -8; dx < 9; dx++) floor = Math.max(floor, blocks.ground(x + dx, z + dz));
    for (let dz = -6; dz < 18; dz++) {
      for (let dx = -8; dx < 9; dx++) {
        for (let y = blocks.ground(x + dx, z + dz); y < floor; y++) blocks.set(x + dx, y, z + dz, Kind.stone);
        for (let y = floor; y < floor + 30; y++) if (blocks.solid(x + dx, y, z + dz)) blocks.set(x + dx, y, z + dz, Kind.air);
        if (dz >= 4 && (Math.abs(dx) === 8 || dz === 17)) blocks.set(x + dx, floor, z + dz, Kind.stone);
        if (dz < 0) for (let y = floor; y < floor + 20; y++) blocks.set(x + dx, y, z + dz, Kind.stone);
      }
    }
    fluid.pour(x + 0.5, z - 3.5, { water: 8, reach: 1.5, seconds: 1e6 });
    await frames(240);
    return [x + 0.5, floor + 1, z + 1.5];
  };
  /** The star strikes, `land` or water, seen from about 140 cells off; returns once it lands. */
  const strike = async (land: boolean) => {
    const light = loam.light!;
    let at: [number, number] = [Math.floor(sx) + 120, Math.floor(sz) + 40];
    if (!land) {
      await hoverAt([Math.floor(sx) - 30, groundAt(sx - 30, sz) + 20, Math.floor(sz)]);
      const pond = lake(30);
      if (!pond) return undefined;
      at = pond;
    }
    const [x, z] = at;
    const watch: V3 = land ? [x + 90, groundAt(x, z) + 40, z + 110] : [x - 110, groundAt(x, z) + 40, z + 90];
    await hoverAt(watch);
    await hoverAt([watch[0], groundAt(watch[0], watch[2]) + 30, watch[2]]);
    await until(() => blocks.holds(x, z), 200);
    const ground = land ? groundAt(x, z) : SEA;
    lookAt([x, ground + 6, z]);
    await settle();
    light.star([x + 0.5, ground, z + 0.5]);
    // The strike by day, so its dust shows
    day.hour = 16.5;
    return {
      at: [x, ground, z] as V3,
      landed: () => until(() => light.debug().falling?.landed === true, 150),
    };
  };

  day.hour = 9.5;
  await hoverAt([sx, groundAt(sx, sz) + 30, sz]);
  // The water settles in its window before anything is filmed
  await frames(90);

  return {
    shot, loam, player, blocks, day, frames, until, lookAt, groundAt, hoverAt, drop, tap, settle, lake, turf, cliff, strike,
    record(name: string) {
      recording = spawn("ffmpeg", ["-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", `${width}x${height}`, "-r", "30", "-i", "-", "-vf", "scale=1280:-2", "-c:v", "libx264", "-crf", "20", "-preset", "slow", "-pix_fmt", "yuv420p", outputPath(`motes/${name}-${TAG}.mp4`)]);
    },
    async stop() {
      const done = recording;
      recording = undefined;
      if (!done) return;
      done.stdin!.end();
      await new Promise((resolve) => done.on("close", resolve));
    },
    async still(name: string) {
      savePng(`motes/${name}-${TAG}`, width, height, await pixelsOf(shot.root, shot.surface.texture));
    },
  };
}

it.runIf(!COST)("films the motes", { timeout: 1_800_000 }, async () => {
  const r = await rig(1600, 900);
  const { player, blocks, frames, until, lookAt, groundAt, hoverAt, drop, tap, settle, still, record, stop } = r;
  const notes: Record<string, unknown> = {};
  try {
    if (PARTS.includes("landing")) {
      const [x, z] = r.turf;
      await hoverAt([x + 0.5, groundAt(x, z) + 1.7, z + 0.5]);
      await drop(120);
      player.face(Math.PI * 0.5, -0.42);
      await settle();
      notes.landing = { at: [x, z], kind: blocks.get(x, blocks.ground(x, z) - 1, z) };
      record("landing");
      await frames(15);
      // A hop, then a drop of fifteen cells
      await tap("Space");
      await until(() => !player.grounded, 15);
      await until(() => player.grounded, 60);
      await frames(25);
      await still("landing-hop");
      await hoverAt([x + 0.5, groundAt(x, z) + 16.7, z + 0.5]);
      player.face(Math.PI * 0.5, -0.55);
      await drop(120);
      await frames(4);
      await still("landing-drop");
      await frames(40);
      // Wings opened in a fall, a glide down to the turf and its slide
      await hoverAt([x - 30.5, groundAt(x - 30, z) + 18, z + 0.5]);
      player.face(-Math.PI * 0.5, -0.3);
      if (player.flying) player.toggleFlying();
      await frames(10);
      await tap("Space");
      player.face(-Math.PI * 0.5, -0.6);
      await until(() => player.grounded || player.swimming, 300);
      player.face(-Math.PI * 0.5, -0.35);
      await frames(4);
      await still("landing-slide");
      await frames(50);
      // A fall into the lake
      const pond = r.lake();
      if (pond) {
        const [px, pz] = pond;
        await hoverAt([px + 0.5, SEA + 9, pz + 4.5]);
        lookAt([px + 0.5, SEA, pz - 3]);
        await drop(120);
        player.face(player.yaw, -0.2);
        await frames(3);
        await still("landing-splash");
        await frames(45);
      }
      await stop();
    }

    if (PARTS.includes("falls")) {
      const foot = await r.cliff();
      r.day.hour = 16.5;
      notes.falls = { foot };
      // Near, at the basin's rim; then from sixty cells off across it, toward the low sun and away
      await hoverAt([foot[0] + 4, foot[1] + 2, foot[2] + 16]);
      lookAt([foot[0], foot[1] + 5, foot[2]]);
      await settle(60);
      record("falls");
      await frames(150);
      await still("falls-near");
      for (const [name, dx, dz] of [["falls-far", 0, 60], ["falls-far-side", 55, 20]] as const) {
        await hoverAt([foot[0] + dx, foot[1] + 13, foot[2] + dz]);
        lookAt([foot[0], foot[1] + 7, foot[2]]);
        await settle(30);
        await frames(120);
        await still(name);
      }
      await stop();
      r.day.hour = 9.5;
    }

    if (PARTS.includes("strike")) {
      for (const land of [true, false]) {
        const name = land ? "strike-land" : "strike-water";
        const struck = await r.strike(land);
        if (!struck) continue;
        record(name);
        await struck.landed();
        await frames(20);
        await still(`${name}-burst`);
        await frames(70);
        await still(`${name}-settling`);
        await frames(60);
        await stop();
        notes[name] = { at: struck.at };
        await frames(120);
      }
    }
  } finally {
    await stop();
    writeFileSync(outputPath(`motes/notes-${TAG}.json`), JSON.stringify(notes, null, 2));
    r.shot.destroy();
  }
});

it.runIf(COST)("costs the motes", { timeout: 1_800_000 }, async () => {
  // Frames timed at 2560×1440: recorded is the CPU's part, completed adds the GPU's
  let times: [number, number][] | undefined;
  const r = await rig(2560, 1440, (began, recorded, completed) => times?.push([recorded - began, completed - began]));
  const { player, frames, until, lookAt, groundAt, hoverAt, drop, settle } = r;
  const results: Record<string, { frame: number; p90: number; cpu: number; of: number }> = {};
  const sorted = (values: number[]) => [...values].sort((a, b) => a - b);
  const timed = async (run: () => Promise<unknown>) => {
    times ??= [];
    await run();
  };
  const report = (label: string) => {
    const all = times ?? [];
    times = undefined;
    const frame = sorted(all.map((time) => time[1]));
    const cpu = sorted(all.map((time) => time[0]));
    results[label] = { frame: frame[Math.floor(frame.length / 2)]!, p90: frame[Math.floor(frame.length * 0.9)]!, cpu: cpu[Math.floor(cpu.length / 2)]!, of: all.length };
  };
  try {
    // A drop of fifteen cells onto the turf, six times, timed over the second and a half after each landing
    const [x, z] = r.turf;
    for (let n = 0; n < 6; n++) {
      await hoverAt([x + 0.5, groundAt(x, z) + 16.7, z + 0.5]);
      player.face(Math.PI * 0.5, -0.55);
      await drop(120);
      await timed(() => frames(90, 1 / 60));
    }
    report("landing");
    // The falls' mist from the basin's rim, where its puffs fill the view
    const foot = await r.cliff();
    r.day.hour = 16.5;
    await hoverAt([foot[0] + 4, foot[1] + 2, foot[2] + 16]);
    lookAt([foot[0], foot[1] + 5, foot[2]]);
    await settle(240);
    await timed(() => frames(300, 1 / 60));
    report("falls-near");
    // The strike's six seconds after it lands, on land and on water
    for (const land of [true, false]) {
      const struck = await r.strike(land);
      if (!struck) continue;
      await struck.landed();
      await timed(() => frames(360, 1 / 60));
      report(land ? "strike-land" : "strike-water");
      await until(() => false, 120);
    }
  } finally {
    writeFileSync(outputPath(`motes/cost-${TAG}.json`), JSON.stringify(results, null, 2));
    r.shot.destroy();
  }
});
