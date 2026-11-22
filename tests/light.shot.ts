import { spawn } from "node:child_process";
import { writeFileSync } from "node:fs";
import { it } from "vitest";
import { QUALITY } from "../src/scene.ts";
import { outputPath, pixelsOf, savePng, stage } from "./shoot.ts";

/**
 * Plays the First Light toy through on dawn.node and keeps stills and a clip of it in
 * shots/generated/light/: a star's arc, the sky lit at its strike, its trail lighting up, and its
 * crater by night and by day.
 */
const WIDTH = 1600;
const HEIGHT = 900;

type V3 = [number, number, number];

/** A stage with the toy on and the helpers a play-through needs. */
async function play() {
  const shot = await stage(WIDTH, HEIGHT, { ...QUALITY.medium, light: true, aim: false });
  const { loam } = shot;
  const { player, blocks, terrain, day } = loam;
  const light = loam.light!;
  const notes: Record<string, unknown> = {};
  const log = (line: string) => ((notes.log ??= [] as string[]) as string[]).push(line);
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
  const record = (name: string) => {
    recording = spawn("ffmpeg", ["-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", `${WIDTH}x${HEIGHT}`, "-r", "30", "-i", "-", "-vf", "scale=1280:-2", "-c:v", "libx264", "-crf", "20", "-preset", "slow", "-pix_fmt", "yuv420p", outputPath(`light/clip-${name}.mp4`)]);
  };
  const stop = async () => {
    const done = recording!;
    recording = undefined;
    done.stdin!.end();
    await new Promise((resolve) => done.on("close", resolve));
  };
  const capture = async (name: string, extra?: Record<string, unknown>) => {
    savePng(`light/${name}`, WIDTH, HEIGHT, await pixelsOf(shot.root, shot.surface.texture));
    notes[name] = { eye: player.eye.map((v) => Math.round(v)), hour: Number(day.hour.toFixed(2)), ...extra };
  };
  /** Faces the eye from where it is towards a point. */
  const lookAt = (target: readonly number[]) => {
    const eye = player.eye;
    const [dx, dy, dz] = [target[0]! - eye[0], target[1]! - eye[1], target[2]! - eye[2]];
    player.face(Math.atan2(-dx, -dz), Math.atan2(dy, Math.hypot(dx, dz)));
  };
  const groundAt = (x: number, z: number) => (blocks.holds(Math.floor(x), Math.floor(z)) ? blocks.ground(Math.floor(x), Math.floor(z)) : (terrain.heightAt(x, z) ?? 0));
  /** Hovers the eye at a point in flight, the land loaded under it. */
  const hoverAt = async (eye: readonly number[]) => {
    if (!player.flying) player.toggleFlying();
    const put = () => player.position.splice(0, 3, eye[0]!, eye[1]! - (player.eye[1] - player.position[1]), eye[2]!);
    put();
    const [x, z] = [Math.floor(eye[0]!), Math.floor(eye[2]!)];
    await until(() => blocks.ready && blocks.holds(x, z) && blocks.ground(x, z) > 0, 400);
    await frames(20);
    put();
  };
  /** Hovers `over` cells above the land at a column, looking at a point. */
  const hoverOver = async (x: number, z: number, over: number, target: readonly number[]) => {
    await hoverAt([x, (terrain.heightAt(x, z) ?? 100) + over, z]);
    await hoverAt([x, groundAt(x, z) + over, z]);
    lookAt(target);
  };
  /** Stands the player on the ground at a column, on foot. */
  const standAt = async (x: number, z: number) => {
    await hoverAt([x + 0.5, (terrain.heightAt(x, z) ?? 200) + 60, z + 0.5]);
    player.toggleFlying();
    player.position.splice(0, 3, x + 0.5, blocks.ground(x, z) + 0.01, z + 0.5);
    await frames(15);
  };
  /** Settles the picture where the eye now looks, then lets TAA gather. */
  const settle = async (count = 12) => {
    loam.settle();
    await frames(count, 1 / 60);
  };
  /** Steps flight's speed by `count` notches of the wheel, up faster or down slower. */
  const notch = async (count: number) => {
    for (let n = 0; n < Math.abs(count); n++) {
      player.scroll(count > 0 ? -100 : 100);
      await frames(1);
      await frames(1);
    }
  };

  /**
   * Calls a star from the first monument's top at night and watches it: its arc, the sky lit at its
   * strike and a second later, and the trail lighting up out from the monument after it. The clip
   * it starts goes on recording.
   */
  const fallStar = async (recorded = true) => {
    await until(() => light.monuments.length > 0 && blocks.ground(light.monuments[0]!.x, light.monuments[0]!.z) >= light.monuments[0]!.top, 900);
    const home = light.monuments[0]!;
    log(`first monument at ${home.x},${home.z} top ${home.top}`);
    const topEye: V3 = [home.x + 0.5, home.top + 1.6, home.z + 0.5];
    // Dusk first, so tonight's own star is not already due; the called star is tonight's
    day.hour = 20.2;
    await hoverAt(topEye);
    await frames(10);
    light.star();
    if (day.hour < 23) day.hour = 23.4;
    const at = light.debug().falling!.at as V3;
    const away = Math.hypot(at[0] - topEye[0], at[1] - topEye[1], at[2] - topEye[2]);
    notes.thump = { distance: Math.round(away), delay: Number((away / 300).toFixed(1)) };
    log(`star at ${at.join(",")}, ${Math.round(away)} cells off`);
    const yaw = Math.atan2(-(at[0] - topEye[0]), -(at[2] - topEye[2]));
    const tilt = async (from: number, to: number, count: number) => {
      for (let n = 1; n <= count; n++) {
        const t = n / count;
        player.face(yaw, from + (to - from) * t * t * (3 - 2 * t));
        await frames(1);
      }
    };
    player.face(yaw, 0.12);
    await settle();
    if (recorded) record("star");
    await until(() => light.debug().falling?.landed === true, 90);
    await frames(4);
    await capture("impact-night", { star: at });
    if (!recorded) await capture("strike", { star: at });
    await frames(30);
    await capture("impact-after-night", { star: at });
    // Down to the trail as it lights up out from the monument, and along it to the horizon
    await tilt(0.12, -0.45, 24);
    await tilt(-0.45, -0.04, Math.round((away / 1500) * 30));
    return { home, topEye, at, yaw };
  };

  /** The crater by night from about 300 cells off and by day from about 60, its dressing laid and its lava poured. */
  const craterStills = async (at: V3, toward: readonly number[]) => {
    const out = [toward[0]! - at[0], toward[2]! - at[2]];
    const [ux, uz] = out.map((v) => v / Math.hypot(out[0]!, out[1]!)) as [number, number];
    const floor: V3 = [at[0], at[1] - 18, at[2]];
    // Close first, so the dressing is laid and lava wells while the window holds the crater
    await hoverOver(at[0] + ux * 60, at[2] + uz * 60, 35, floor);
    await until(() => light.debug().stars.at(-1)?.dressed === true, 60);
    await until(() => (loam.fluid.depthsAt(at[0], at[2])?.lava ?? 0) > 0.2, 600);
    await frames(150);
    await hoverOver(at[0] + ux * 280, at[2] + uz * 280, 90, floor);
    await frames(60);
    await settle();
    await capture("crater-night", { star: at });
    day.hour = 9.5;
    await hoverOver(at[0] + ux * 60, at[2] + uz * 60, 30, floor);
    await frames(30);
    await settle();
    await capture("crater-day", { star: at });
  };

  return { shot, loam, light, player, terrain, day, notes, log, frames, until, record, stop, capture, lookAt, groundAt, hoverAt, hoverOver, standAt, settle, notch, fallStar, craterStills,
    async finish() {
      if (recording) await stop();
      writeFileSync(outputPath("light/notes.json"), JSON.stringify(notes, null, 1));
      shot.destroy();
    },
  };
}

it("lands a star and flies its trail through a swell", async () => {
  const toy = await play();
  const { light, player, day, log, frames, record, stop, capture, lookAt, groundAt, hoverAt, settle, notch } = toy;
  try {
    const { at } = await toy.fallStar(false);
    const star = () => light.debug().stars.at(-1)!;
    // Wait for the whole trail to be lit, then read it
    await frames(240);
    const wisps = (star().trail as V3[]).map((position, n) => ({ position, ...(star().path as { along: number; hover: number }[])[n]! }));
    log(`trail of ${wisps.length} wisps, ${wisps.at(-1)!.along} cells; heights ${wisps.map((one) => one.hover).join(",")}`);
    const crest = wisps.reduce((best, one) => (one.hover > best.hover ? one : best));
    const nearestTo = (along: number) => wisps.reduce((best, one) => (Math.abs(one.along - along) < Math.abs(best.along - along) ? one : best));
    const view = async (eye: V3, target: readonly number[], name: string, extra?: Record<string, unknown>) => {
      await hoverAt(eye);
      await hoverAt(eye);
      lookAt(target);
      await settle();
      await capture(name, extra);
    };

    // From off to one side of the highest swell, a little under its crest, the swell against the land
    day.hour = 11;
    const [start, end] = [wisps[0]!.position, wisps.at(-1)!.position];
    const across = [-(end[2] - start[2]), end[0] - start[0]].map((v, _, all) => v / Math.hypot(all[0]!, all[1]!));
    const top = crest.position;
    const side: V3 = [top[0] + across[0]! * 2000, 0, top[2] + across[1]! * 2000];
    await hoverAt([side[0], top[1], side[2]]);
    side[1] = Math.max(groundAt(side[0], side[2]) + 120, top[1] - 150);
    await view(side, [top[0], top[1] - 170, top[2]], "trail-side", { crest: crest.hover });

    // First person from the highest stretch, looking along it, at golden hour
    day.hour = 17.6;
    const onward = nearestTo(crest.along + 1600).position;
    await view([crest.position[0], crest.position[1] + 2, crest.position[2]], [onward[0], onward[1] - 40, onward[2]], "trail-vista", { hover: crest.hover });

    // The clip: fast along the trail from before the highest swell, over it and down after it
    day.hour = 10.5;
    const from = nearestTo(Math.max(0, crest.along - 2300));
    const to = crest.along + 2300;
    await hoverAt([from.position[0], from.position[1] + 2, from.position[2]]);
    const AHEAD = 350;
    let along = from.along;
    const steer = () => {
      const eye = player.eye;
      const off = (one: (typeof wisps)[number]) => Math.hypot(one.position[0] - eye[0], one.position[2] - eye[2]);
      const nearest = wisps.reduce((best, one) => (off(one) < off(best) ? one : best));
      along = nearest.along;
      const target = wisps.find((one) => one.along > nearest.along && off(one) > AHEAD)?.position ?? at;
      const flat = Math.hypot(target[0] - eye[0], target[2] - eye[2]);
      // Heading by the flight's own keys; height eased towards the wisps ahead, as Space and Shift would
      player.position[1] += (target[1] - eye[1]) * Math.min(1, (1 / 30) * 0.8);
      player.face(Math.atan2(-(target[0] - eye[0]), -(target[2] - eye[2])), Math.max(-0.5, Math.min(0.3, Math.atan2(target[1] - eye[1], flat))) - 0.06);
    };
    steer();
    await settle();
    record("swell");
    const notches = Math.round(Math.log((to - from.along) / 24 / 45) / Math.log(1.25));
    await notch(notches);
    log(`flying at ${Math.round(player.speed)} cells a second from ${from.along} to ${Math.round(to)} past the crest at ${crest.along}, ${crest.hover} up`);
    player.keys.add("KeyW");
    for (let n = 0; n < 27 * 30 && along < to; n++) {
      steer();
      await frames(1);
    }
    player.keys.delete("KeyW");
    await stop();
  } finally {
    await toy.finish();
  }
}, 3_600_000);

it("keeps stills of the glows: the strike, the trail at dusk and at night, a monument at night", async () => {
  const toy = await play();
  const { light, day, frames, capture, lookAt, groundAt, hoverAt, settle } = toy;
  try {
    // The strike's flash at its peak, from the monument's top
    const { home, at } = await toy.fallStar(false);
    await toy.until(() => light.debug().stars.at(-1)?.trail !== undefined, 60);
    await frames(240);
    const star = () => light.debug().stars.at(-1)!;
    const trail = star().trail as V3[];
    const path = star().path as { along: number; hover: number }[];
    const nearestTo = (along: number) => trail[path.reduce((best, one, n) => (Math.abs(one.along - along) < Math.abs(path[best]!.along - along) ? n : best), 0)]!;
    const view = async (eye: V3, target: readonly number[], name: string) => {
      await hoverAt(eye);
      await hoverAt(eye);
      lookAt(target);
      await settle();
      await capture(name, { star: at });
    };
    // Along the trail from 200 cells over the land behind its start, at dusk and at night
    const [first, ahead] = [nearestTo(0), nearestTo(1400)];
    const back = [first[0] - ahead[0], first[2] - ahead[2]].map((v, _, all) => v / Math.hypot(all[0]!, all[1]!));
    const eye: V3 = [first[0] + back[0]! * 250, 0, first[2] + back[1]! * 250];
    await hoverAt([eye[0], 400, eye[2]]);
    eye[1] = groundAt(eye[0], eye[2]) + 200;
    day.hour = 18.9;
    await view(eye, [ahead[0], ahead[1] - 60, ahead[2]], "trail-dusk");
    day.hour = 0.4;
    await frames(10);
    await settle();
    await capture("trail-night", { star: at });
    // The first monument from 70 cells off and 30 over its top, at night
    const side: V3 = [home.x + 0.5 + back[1]! * 70, home.top + 30, home.z + 0.5 - back[0]! * 70];
    await view(side, [home.x + 0.5, home.top - 6, home.z + 0.5], "monument-night");
  } finally {
    await toy.finish();
  }
}, 1_800_000);

it("clears the trees along the trail", async () => {
  const toy = await play();
  const { light, loam, log, frames, hoverAt } = toy;
  try {
    await toy.fallStar(false);
    await frames(240);
    const star = () => light.debug().stars.at(-1)!;
    const count = (star().trail as V3[]).length;
    // Over each way from a wisp to the next: the line between them less the highest cell under it, trees and all
    let least = { clearance: Infinity, at: [0, 0, 0] as V3, n: 0 };
    let clipped = 0;
    let wooded = 0;
    const lifts: number[] = [];
    for (let n = 0; n + 1 < count; n++) {
      const here = (star().trail as V3[])[n]!;
      await hoverAt([here[0], (loam.terrain.heightAt(here[0], here[2]) ?? here[1]) + 30, here[2]]);
      // Long enough for the wisps to sink to the volume's reading of the trees
      await frames(90);
      const [a, b] = [(star().trail as V3[])[n]!, (star().trail as V3[])[n + 1]!];
      const span = Math.hypot(b[0] - a[0], b[2] - a[2]);
      let worst = Infinity;
      let trees = false;
      for (let t = 0; t <= span; t += 2) {
        const [x, z] = [Math.floor(a[0] + ((b[0] - a[0]) * t) / span), Math.floor(a[2] + ((b[2] - a[2]) * t) / span)];
        if (!loam.blocks.holds(x, z)) continue;
        const roof = loam.blocks.roof(x, z) ?? 0;
        if (roof > loam.blocks.ground(x, z) + 2) trees = true;
        const line = a[1] + ((b[1] - a[1]) * t) / span;
        if (line - roof < worst) worst = line - roof;
        if (line - roof < least.clearance) least = { clearance: line - roof, at: [x, Math.round(line), z], n };
      }
      lifts.push(a[1] - (loam.terrain.heightAt(a[0], a[2]) ?? a[1]));
      if (trees) wooded++;
      if (trees && worst < 0) clipped++;
    }
    log(`${count} wisps; ${wooded} ways over trees, ${clipped} clipping one; least clearance ${least.clearance.toFixed(1)} at ${least.at.join(",")} (way ${least.n}); wisps over the land ${lifts.map(Math.round).join(" ")}`);
  } finally {
    await toy.finish();
  }
}, 1_800_000);

it("rides the trail from wisp to wisp", async () => {
  const toy = await play();
  const { light, player, day, log, notes, frames, record, stop, hoverAt, settle, notch } = toy;
  try {
    await toy.fallStar(false);
    await frames(240);
    const star = () => light.debug().stars.at(-1)!;
    const trail = () => (star().trail as V3[]).map((position, n) => ({ position, ...(star().path as { along: number; hover: number; taken: number }[])[n]! }));
    const wisps = trail();
    day.hour = 18.2;
    const first = wisps[1]!;
    await hoverAt([first.position[0], first.position[1] + 3, first.position[2]]);
    // Flown as a player would: W ahead, the view on the next wisp not yet ridden, Space and Shift to keep level with it
    let along = first.along;
    let lazy = false;
    const steer = () => {
      const eye = player.eye;
      const ahead = trail().find((one) => one.along > along && !(one.taken > -Infinity));
      if (!ahead) return false;
      const aim = ahead.position;
      const [dx, dz] = [aim[0] - eye[0], aim[2] - eye[2]];
      const flat = Math.hypot(dx, dz);
      // A lazy line flies 60 cells off to the side of the trail, and over it
      const [ox, oz] = lazy ? [(-dz / flat) * 60, (dx / flat) * 60] : [0, 0];
      const dy = aim[1] + (lazy ? 30 : 0) - eye[1];
      player.face(Math.atan2(-(dx + ox), -(dz + oz)), Math.max(-0.35, Math.min(0.35, Math.atan2(dy, flat))) * 0.6);
      // On a ride its own climb carries the eye; the keys only mend a wide miss
      const slack = player.riding > 0 ? 20 : Math.max(3, flat * 0.05);
      for (const key of ["Space", "ShiftLeft"]) player.keys.delete(key);
      if (dy > slack) player.keys.add("Space");
      else if (dy < -slack) player.keys.add("ShiftLeft");
      // A wisp passed by is let go, as a player flies on
      const [vx, vz] = [player.velocity[0], player.velocity[2]];
      if (Math.hypot(vx, vz) > 50 && dx * vx + dz * vz < 0) {
        log(`missed the wisp at ${ahead.along}: flat ${Math.round(flat)} up ${Math.round(dy)} riding ${player.riding.toFixed(2)}`);
        along = ahead.along;
      }
      return true;
    };
    steer();
    await settle();
    record("boost");
    await notch(3);
    log(`base flight ${Math.round(player.speed)} cells a second from ${first.along} along`);
    player.keys.add("KeyW");
    const speeds: [number, number, number][] = [];
    for (let n = 0; n < 28 * 30; n++) {
      // A lazy stretch in the middle loses the chain, and a good line builds it again
      lazy = n >= 16 * 30 && n < 18.5 * 30;
      if (!steer()) break;
      await frames(1);
      if (n % 15 === 0) speeds.push([Number((n / 30).toFixed(1)), Math.round(Math.hypot(...player.velocity)), light.debug().chain as number]);
    }
    for (const key of ["KeyW", "Space", "ShiftLeft"]) player.keys.delete(key);
    notes.boost = { speeds, along };
    await stop();
  } finally {
    await toy.finish();
  }
}, 1_800_000);
