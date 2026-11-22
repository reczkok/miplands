import { spawn } from "node:child_process";
import { writeFileSync } from "node:fs";
import { expect, it } from "vitest";
import { SEA } from "../src/cells.ts";
import { QUALITY } from "../src/scene.ts";
import { outputPath, pixelsOf, stage } from "./shoot.ts";

/**
 * Films a monument and a relay standing up where they are set, on dawn.node into
 * shots/generated/monument/: the ghost moving over the land with a star carried, from invalid to
 * valid, and set down; the monument rising from about 100 cells out and 8 up, then a pull back;
 * and a relay. `COST=1` times a rise at 2560×1440 instead, under a time hold.
 */
const COST = process.env.COST === "1";

type V3 = [number, number, number];

async function rig(width: number, height: number, frameTiming?: (began: number, recorded: number, completed: number) => void) {
  const shot = await stage(width, height, { ...QUALITY.medium, light: true, aim: false, frameTiming });
  const { loam } = shot;
  const { player, blocks, terrain, day } = loam;
  const light = loam.light!;
  let recording: ReturnType<typeof spawn> | undefined;
  const notes: Record<string, unknown> = {};

  const frames = async (count: number, dt = 1 / 30, each?: (n: number) => void) => {
    for (let n = 0; n < count; n++) {
      each?.(n);
      await shot.run(1, dt);
      if (recording) recording.stdin!.write(await pixelsOf(shot.root, shot.surface.texture));
    }
  };
  const until = async (done: () => boolean, most: number, each?: () => void) => {
    for (let n = 0; n < most && !done(); n++) await frames(1, 1 / 30, each);
    return done();
  };
  const record = (name: string) => {
    recording = spawn("ffmpeg", ["-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", `${width}x${height}`, "-r", "30", "-i", "-", "-vf", "scale=1280:-2", "-c:v", "libx264", "-crf", "20", "-preset", "slow", "-pix_fmt", "yuv420p", outputPath(`monument/${name}.mp4`)]);
  };
  /** Stops filming for a while, as a cut the view hides, and goes on. */
  let held: typeof recording;
  const pause = () => {
    held = recording;
    recording = undefined;
  };
  const resume = () => {
    recording = held;
    held = undefined;
  };
  const stop = async () => {
    const done = recording!;
    recording = undefined;
    done.stdin!.end();
    await new Promise((resolve) => done.on("close", resolve));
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
  /** Holds the eye at a point in flight for one frame, as a camera move does. */
  const holdAt = (eye: readonly number[]) => {
    player.position.splice(0, 3, eye[0]!, eye[1]! - (player.eye[1] - player.position[1]), eye[2]!);
    player.velocity.fill(0);
  };
  const standAt = async (x: number, z: number) => {
    await hoverAt([x + 0.5, (terrain.heightAt(x, z) ?? 200) + 60, z + 0.5]);
    player.toggleFlying();
    player.position.splice(0, 3, x + 0.5, blocks.ground(x, z) + 0.01, z + 0.5);
    await frames(15);
  };
  const settle = async (count = 12) => {
    loam.settle();
    await frames(count, 1 / 60);
  };
  /** Gentle, treeless dry land over a square `half` cells either side of a column. */
  const gentle = (x: number, z: number, half: number) => {
    let [low, high] = [Infinity, -Infinity];
    for (let dz = -half; dz <= half; dz++) {
      for (let dx = -half; dx <= half; dx++) {
        const land = terrain.landAt(x + dx, z + dz);
        if (land === undefined || land < SEA + 2 || terrain.treeAt(x + dx, z + dz) !== false) return false;
        [low, high] = [Math.min(low, land), Math.max(high, land)];
      }
    }
    return high - low <= 4;
  };

  /** A site for a monument out from the first, with the eye 40 cells further out from where it aims at it, standing. */
  const site = async () => {
    await until(() => light.monuments.length > 0 && blocks.ground(light.monuments[0]!.x, light.monuments[0]!.z) >= light.monuments[0]!.top, 900);
    const home = light.monuments[0]!;
    for (const out of [150, 200, 120, 250]) {
      for (let k = 0; k < 16; k++) {
        const angle = (k / 16) * Math.PI * 2;
        const [sin, cos] = [Math.sin(angle), Math.cos(angle)];
        const [x, z] = [Math.round(home.x + sin * out), Math.round(home.z + cos * out)];
        const [ex, ez] = [Math.round(x + sin * 40), Math.round(z + cos * 40)];
        if (!gentle(x, z, 5) || !gentle(ex, ez, 1)) continue;
        await standAt(ex, ez);
        const target: V3 = [x + 0.5, groundAt(x, z), z + 0.5];
        lookAt(target);
        await frames(3);
        const aim = light.aim(true);
        if (!aim?.ok || Math.hypot(aim.x - x, aim.z - z) > 3) continue;
        notes.site = { home: [home.x, home.z], at: [aim.x, aim.y, aim.z], eye: [ex, ez] };
        return { home, at: [aim.x + 0.5, aim.y, aim.z + 0.5] as V3, eye: [ex, ez] as [number, number], angle };
      }
    }
    throw new Error("no site for a monument");
  };

  return { shot, loam, light, player, day, notes, frames, until, record, pause, resume, stop, lookAt, groundAt, hoverAt, holdAt, standAt, settle, site, gentle };
}

it.runIf(!COST)("films a monument and a relay standing up", { timeout: 1_800_000 }, async () => {
  const r = await rig(1600, 900);
  const { light, player, day, notes, frames, until, record, stop, lookAt, groundAt, hoverAt, holdAt, standAt, settle } = r;
  try {
    day.hour = 10.5;
    const { at, angle } = await r.site();
    const [sin, cos] = [Math.sin(angle), Math.cos(angle)];
    const back = [Math.cos(angle), -Math.sin(angle)];

    // A relay first, off to one side of the site, from 14 cells out
    let relay: V3 | undefined;
    for (const side of [30, -30, 45, -45]) {
      const [x, z] = [Math.round(at[0] + back[0]! * side), Math.round(at[2] + back[1]! * side)];
      if (!r.gentle(x, z, 1)) continue;
      await standAt(Math.round(x + sin * 14), Math.round(z + cos * 14));
      lookAt([x + 0.5, groundAt(x, z), z + 0.5]);
      await frames(3);
      if (light.aim(false)?.ok) {
        relay = [x, groundAt(x, z), z];
        break;
      }
    }
    if (relay) {
      // Filmed from 18 cells out and 3 up, the view held on the pillar; set down from 14 out, off film
      const near: V3 = [relay[0] + 0.5 + sin * 14, groundAt(relay[0] + sin * 14, relay[2] + cos * 14) + 1.7, relay[2] + 0.5 + cos * 14];
      // Round to a side from which nothing stands between the view and the pillar
      const { blocks } = r.loam;
      const seen = (from: readonly number[], to: readonly number[]) => {
        const steps = Math.ceil(Math.hypot(to[0]! - from[0]!, to[1]! - from[1]!, to[2]! - from[2]!) * 2);
        for (let n = 1; n < steps - 4; n++) {
          const [x, y, z] = [0, 1, 2].map((axis) => Math.floor(from[axis]! + ((to[axis]! - from[axis]!) * n) / steps)) as V3;
          if (!blocks.holds(x, z) || blocks.get(x, y, z) !== 0) return false;
        }
        return true;
      };
      const viewOf = (a: number): V3 => {
        const [x, z] = [relay![0] + 0.5 + Math.sin(a) * 18, relay![2] + 0.5 + Math.cos(a) * 18];
        return [x, Math.max(groundAt(x, z), relay![1]) + 3, z];
      };
      const turn = [0, 0.3, -0.3, 0.6, -0.6, 0.9, -0.9, 1.2, -1.2, 1.6, -1.6].find((a) => [0.5, 3, 6].every((up) => seen(viewOf(angle + a), [relay![0] + 0.5, relay![1] + up, relay![2] + 0.5]))) ?? 0;
      notes.relayTurn = turn;
      const [vx, , vz] = viewOf(angle + turn);
      const view: V3 = [vx, Math.max(groundAt(vx, vz), relay[1]) + 3, vz];
      const middle: V3 = [relay[0] + 0.5, relay[1] + 3, relay[2] + 0.5];
      const hold = () => {
        holdAt(view);
        lookAt(middle);
      };
      await hoverAt(view);
      hold();
      await settle(20);
      hold();
      record("relay");
      await frames(15, 1 / 30, hold);
      r.pause();
      const aimFromNear = () => {
        holdAt(near);
        lookAt([relay![0] + 0.5, relay![1], relay![2] + 0.5]);
      };
      await frames(2, 1 / 30, aimFromNear);
      await until(() => light.aim(false)?.ok === true, 200, aimFromNear);
      aimFromNear();
      const aimed = light.aim(false)!;
      expect(Math.hypot(aimed.x - relay[0], aimed.z - relay[2])).toBeLessThan(3);
      light.use();
      notes.relay = { at: relay, standing: light.standing };
      hold();
      r.resume();
      await until(() => light.standing === undefined, 200, hold);
      await frames(45, 1 / 30, hold);
      await stop();
    }

    // The ghost over the land with a star carried: from where the view first finds no place, round to the site, and set down
    const over: V3 = [at[0] + sin * 50, groundAt(at[0] + sin * 50, at[2] + cos * 50) + 22, at[2] + cos * 50];
    await hoverAt(over);
    light.hand();
    lookAt(at);
    const [yaw, pitch] = [player.yaw, player.pitch];
    let from = 0;
    for (const turn of [0.35, -0.35, 0.6, -0.6, 0.9, -0.9]) {
      player.face(yaw + turn, pitch);
      await frames(2);
      const aim = light.aim(true);
      if (aim && !aim.ok) {
        from = turn;
        notes.invalid = aim.why;
        break;
      }
    }
    player.face(yaw + from, pitch);
    await settle(20);
    record("aim");
    await frames(20, 1 / 30, () => holdAt(over));
    await frames(75, 1 / 30, (n) => {
      holdAt(over);
      const t = n / 74;
      player.face(yaw + from * (1 - t * t * (3 - 2 * t)), pitch);
    });
    await frames(20, 1 / 30, () => holdAt(over));
    notes.aimed = light.aim(true);
    light.haul();
    await frames(75, 1 / 30, () => holdAt(over));
    await stop();
    await until(() => light.standing === undefined, 400, () => holdAt(over));
    notes.monuments = light.monuments.length;
  } finally {
    writeFileSync(outputPath("monument/notes.json"), JSON.stringify(notes, null, 2));
    r.shot.destroy();
  }
});

it.runIf(!COST)("films a monument rising from 100 cells out, then a pull back", { timeout: 1_800_000 }, async () => {
  const r = await rig(1600, 900);
  const { light, day, notes, frames, until, record, pause, resume, stop, lookAt, groundAt, hoverAt, holdAt, settle } = r;
  try {
    day.hour = 10.5;
    const { at, eye, angle } = await r.site();
    const [sin, cos] = [Math.sin(angle), Math.cos(angle)];
    // The whole column and its foot in frame throughout, from 100 cells out and 8 up
    const tall = 66;
    const middle: V3 = [at[0], at[1] + tall * 0.42, at[2]];
    const [vx, vz] = [at[0] + sin * 100, at[2] + cos * 100];
    const view: V3 = [vx, Math.max(groundAt(vx, vz), at[1]) + 8, vz];
    await hoverAt(view);
    light.hand();
    const hold = () => {
      holdAt(view);
      lookAt(middle);
    };
    hold();
    await settle(20);
    hold();
    record("rise");
    await frames(20, 1 / 30, hold);
    // Set down as the player would, from 40 cells out where the land is read, off film
    pause();
    const near: V3 = [eye[0] + 0.5, groundAt(eye[0], eye[1]) + 1.7, eye[1] + 0.5];
    const aimFromNear = () => {
      holdAt(near);
      lookAt(at);
    };
    await frames(2, 1 / 30, aimFromNear);
    await until(() => light.aim(true)?.ok === true, 300, aimFromNear);
    aimFromNear();
    const top = light.monuments.length;
    notes.aimed = light.aim(true);
    light.haul();
    resume();
    notes.standing = light.standing;
    hold();
    await until(() => light.standing === undefined, 300, hold);
    await frames(40, 1 / 30, hold);
    notes.monuments = [top, light.monuments.length];
    // The pull back: out and up, the monument held in the middle
    await frames(110, 1 / 30, (n) => {
      const t = n / 109;
      const e = t * t * (3 - 2 * t);
      holdAt([view[0] + sin * 90 * e, view[1] + 45 * e, view[2] + cos * 90 * e]);
      lookAt(middle);
    });
    await frames(20, 1 / 30, () => lookAt(middle));
    await stop();
  } finally {
    writeFileSync(outputPath("monument/rise.json"), JSON.stringify(notes, null, 2));
    r.shot.destroy();
  }
});

it.runIf(COST)("costs a monument rising", { timeout: 1_800_000 }, async () => {
  let times: [number, number][] | undefined;
  const r = await rig(2560, 1440, (began, recorded, completed) => times?.push([recorded - began, completed - began]));
  const { light, day, frames, until, lookAt, standAt, settle } = r;
  const results: Record<string, unknown> = {};
  const sorted = (values: number[]) => [...values].sort((a, b) => a - b);
  const report = (label: string, all: [number, number][]) => {
    const frame = sorted(all.map((time) => time[1]));
    const cpu = sorted(all.map((time) => time[0]));
    const at = (values: number[], share: number) => Number(values[Math.floor(values.length * share)]!.toFixed(2));
    results[label] = { frame: at(frame, 0.5), p90: at(frame, 0.9), most: Number(frame.at(-1)!.toFixed(2)), cpu: at(cpu, 0.5), cpuMost: Number(cpu.at(-1)!.toFixed(2)), of: all.length };
  };
  try {
    day.hour = 10.5;
    const { at, eye } = await r.site();
    await standAt(eye[0], eye[1]);
    light.hand();
    lookAt(at);
    await settle(240);
    times = [];
    await frames(240, 1 / 60);
    report("before", times);
    times = [];
    light.haul();
    expect(light.standing).toBe("monument");
    await until(() => light.standing === undefined, 900);
    // From the frame it tops out, laying the column and rubble, to the frame it stands
    const out = 7 * 30 - 1;
    results.topOut = times.slice(out).map(([cpu, frame]) => ({ frame: Number(frame.toFixed(2)), cpu: Number(cpu.toFixed(2)) }));
    report("rising", times.slice(0, out));
    times = [];
    await frames(240, 1 / 60);
    report("after", times);
    times = undefined;
  } finally {
    writeFileSync(outputPath("monument/cost.json"), JSON.stringify(results, null, 2));
    r.shot.destroy();
  }
});
