import { spawn } from "node:child_process";
import { writeFileSync } from "node:fs";
import { it } from "vitest";
import { SEA } from "../src/cells.ts";
import { QUALITY } from "../src/scene.ts";
import { outputPath, pixelsOf, savePng, stage } from "./shoot.ts";

/**
 * Films where a hearth may be staked, on dawn.node into shots/generated/reach/: a chain of relays
 * out from the first monument, the glimmer over the ground the dawn light reaches from the street,
 * 60 and 200 cells up, a hearth staked there and the next dawn running down to it. `COST=1` times
 * the glimmer at 2560×1440 instead, off and on in one run, to run under a time hold.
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
  const record = (name: string) => {
    recording = spawn("ffmpeg", ["-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", `${width}x${height}`, "-r", "30", "-i", "-", "-vf", "scale=1280:-2", "-c:v", "libx264", "-crf", "20", "-preset", "slow", "-pix_fmt", "yuv420p", outputPath(`reach/${name}.mp4`)]);
  };
  const stop = async () => {
    const done = recording!;
    recording = undefined;
    done.stdin!.end();
    await new Promise((resolve) => done.on("close", resolve));
  };
  const capture = async (name: string) => {
    savePng(`reach/${name}`, width, height, await pixelsOf(shot.root, shot.surface.texture));
    notes[name] = { eye: player.eye.map(Math.round), hour: Number(day.hour.toFixed(2)), glimmers: light.debug().glimmers };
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
  /** Dry land over the sea, no tree, no steeper than a step in three cells. */
  const gentle = (x: number, z: number) => {
    const land = terrain.landAt(x, z);
    if (land === undefined || land < SEA + 1 || terrain.treeAt(x, z) !== false) return false;
    const y = terrain.heightAt(x, z)!;
    return [[3, 0], [-3, 0], [0, 3], [0, -3]].every(([dx, dz]) => Math.abs((terrain.heightAt(x + dx!, z + dz!) ?? -99) - y) <= 1);
  };

  /** A chain of `count` relays out from the first monument, each about `apart` cells on, joined to the light. */
  const chain = async (count: number, apart: number) => {
    await until(() => light.monuments.length > 0 && blocks.ground(light.monuments[0]!.x, light.monuments[0]!.z) >= light.monuments[0]!.top, 900);
    const home = light.monuments[0]!;
    let [px, pz] = [home.x, home.z];
    let heading: number | undefined;
    const feet: V3[] = [];
    for (let n = 0; n < count; n++) {
      const tries = heading === undefined ? Array.from({ length: 12 }, (_, k) => (k / 12) * Math.PI * 2) : [0, 0.3, -0.3, 0.6, -0.6, 0.9, -0.9].map((turn) => heading! + turn);
      let placed = false;
      for (const angle of tries) {
        for (const reach of [apart, apart * 0.75]) {
          const [x, z] = [Math.round(px + Math.sin(angle) * reach), Math.round(pz + Math.cos(angle) * reach)];
          if (!gentle(x, z)) continue;
          // Stood back from the spot and aiming at it, as a relay is set
          await standAt(Math.round(x - Math.sin(angle) * 8), Math.round(z - Math.cos(angle) * 8));
          lookAt([x + 0.5, groundAt(x, z), z + 0.5]);
          await frames(2);
          const before = light.nodes.length;
          light.use();
          await until(() => light.standing === undefined, 300);
          await frames(4);
          if (light.nodes.length === before) continue;
          if (light.debug().steps.at(-1)! < Infinity) {
            heading = angle;
            [px, pz] = [x, z];
            feet.push([x, blocks.ground(x, z), z]);
            placed = true;
            break;
          }
          // Taken back from its top, where it stands
          await standAt(x, z);
          light.use();
          await frames(4);
        }
        if (placed) break;
      }
      if (!placed) break;
    }
    notes.monument = [home.x, home.top, home.z];
    notes.relays = feet;
    return { home, feet, heading: heading ?? 0 };
  };

  /** Ground the light reaches and a hearth may stand on, as far from `from` as `out` and towards `heading`. */
  const hearthSite = (from: readonly number[], heading: number, out: number) => {
    for (let reach = out; reach > 20; reach -= 10) {
      for (const turn of [0, 0.4, -0.4, 0.8, -0.8, 1.2, -1.2]) {
        const [x, z] = [Math.round(from[0]! + Math.sin(heading + turn) * reach), Math.round(from[2]! + Math.cos(heading + turn) * reach)];
        if (gentle(x, z) && light.reaches(x, z)) return [x + 0.5, groundAt(x, z), z + 0.5] as V3;
      }
    }
    return undefined;
  };

  return { shot, loam, light, player, day, notes, frames, until, record, stop, capture, lookAt, groundAt, hoverAt, standAt, settle, chain, hearthSite };
}

it.runIf(!COST)("films where a hearth may be staked and the dawn reaching it", { timeout: 1_800_000 }, async () => {
  const r = await rig(1600, 900);
  const { light, player, day, notes, frames, until, record, stop, capture, lookAt, groundAt, hoverAt, standAt, settle } = r;
  try {
    const { home, feet, heading } = await r.chain(3, 190);
    const last = feet.at(-1)!;
    const site = r.hearthSite(last, heading, 120);
    notes.site = site;
    if (!site) throw new Error("no ground the light reaches to stake a hearth on");
    const ahead = (from: readonly number[], out: number, up = 0): V3 => [from[0]! + Math.sin(heading) * out, from[1]! + up, from[2]! + Math.cos(heading) * out];

    // The glimmer by day and at dusk: from the street by the last relay, from 60 and 200 cells up behind it
    const views: [string, () => Promise<void>][] = [
      ["street", async () => {
        const [x, z] = [Math.round(last[0] - Math.sin(heading) * 30), Math.round(last[2] - Math.cos(heading) * 30)];
        await standAt(x, z);
        lookAt(ahead([last[0], player.eye[1], last[2]], 90, -1));
      }],
      ["60", async () => {
        const at = ahead(last, -120);
        await hoverAt([at[0], groundAt(at[0], at[2]) + 60, at[2]]);
        lookAt(ahead(last, 60, -10));
      }],
      ["200", async () => {
        const at = ahead(last, -260);
        await hoverAt([at[0], groundAt(at[0], at[2]) + 200, at[2]]);
        lookAt(ahead(last, 20, -20));
      }],
    ];
    for (const [hour, label] of [[11, "day"], [18.3, "dusk"]] as const) {
      for (const [name, go] of views) {
        day.hour = hour;
        await go();
        light.glimmer(false);
        await frames(30);
        await settle(30);
        if (name === "60") await capture(`off-${name}-${label}`);
        light.glimmer(true);
        await until(() => false, 150);
        await settle(30);
        await capture(`glimmer-${name}-${label}`);
      }
    }

    // A clip: the glimmer fades in, the hearth is staked and the glimmer goes, then the next dawn runs down to it
    light.glimmer(false);
    const eye = ahead(site, -90);
    await hoverAt([eye[0], groundAt(eye[0], eye[2]) + 45, eye[2]]);
    lookAt(site);
    day.hour = 18.6;
    await frames(60);
    await settle(20);
    record("stake");
    await frames(20);
    light.glimmer(true);
    await frames(120);
    const hearth = light.hearth(site)!;
    await frames(50);
    light.glimmer(false);
    await frames(25);
    await stop();

    // The dawn: from a little further back and higher, the last relay and the hearth in view
    const back = ahead(site, -170);
    await hoverAt([back[0], groundAt(back[0], back[2]) + 70, back[2]]);
    lookAt([(site[0] + last[0]) / 2, site[1], (site[2] + last[2]) / 2]);
    day.hour = 4.6;
    await frames(30);
    await settle(20);
    record("dawn");
    await frames(20);
    light.dawn();
    await until(() => hearth.lit, 600);
    notes.lit = hearth.lit;
    await frames(10);
    await capture("hearth-lit");
    await frames(80);
    await stop();
    await capture("hearth-after");
    notes.home = [home.x, home.z];
    notes.player = player.position.map(Math.round);
  } finally {
    writeFileSync(outputPath("reach/notes.json"), JSON.stringify(notes, null, 2));
    r.shot.destroy();
  }
});

it.runIf(COST)("costs the glimmer", { timeout: 1_800_000 }, async () => {
  let times: [number, number][] | undefined;
  const r = await rig(2560, 1440, (began, recorded, completed) => times?.push([recorded - began, completed - began]));
  const { light, day, frames, lookAt, groundAt, hoverAt, settle } = r;
  const results: Record<string, { frame: number; p90: number; cpu: number; cpuMost: number; of: number }> = {};
  const sorted = (values: number[]) => [...values].sort((a, b) => a - b);
  const timed = async (label: string, count: number) => {
    times = [];
    await frames(count, 1 / 60);
    const all = times;
    times = undefined;
    const frame = sorted(all.map((time) => time[1]));
    const cpu = sorted(all.map((time) => time[0]));
    const at = (values: number[], share: number) => Number(values[Math.floor(values.length * share)]!.toFixed(2));
    results[label] = { frame: at(frame, 0.5), p90: at(frame, 0.9), cpu: at(cpu, 0.5), cpuMost: Number(cpu.at(-1)!.toFixed(2)), of: all.length };
  };
  try {
    const { feet, heading } = await r.chain(3, 190);
    const last = feet.at(-1)!;
    // The worst view: 60 up behind the last relay, looking out over the ground it reaches
    const at: V3 = [last[0] - Math.sin(heading) * 120, 0, last[2] - Math.cos(heading) * 120];
    day.hour = 16;
    await hoverAt([at[0], groundAt(at[0], at[2]) + 60, at[2]]);
    lookAt([last[0] + Math.sin(heading) * 60, last[1] - 10, last[2] + Math.cos(heading) * 60]);
    await settle(240);
    for (const round of [1, 2]) {
      light.glimmer(false);
      await frames(60, 1 / 60);
      await timed(`off-${round}`, 300);
      light.glimmer(true);
      // The first frames read the ground, at most the budget's milliseconds each
      await timed(`reading-${round}`, 60);
      await frames(120, 1 / 60);
      await timed(`on-${round}`, 300);
    }
    results.glimmers = { frame: light.debug().glimmers, p90: 0, cpu: 0, cpuMost: 0, of: 0 };
  } finally {
    writeFileSync(outputPath("reach/cost.json"), JSON.stringify(results, null, 2));
    r.shot.destroy();
  }
});
