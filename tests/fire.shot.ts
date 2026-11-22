import { spawn } from "node:child_process";
import { writeFileSync } from "node:fs";
import { it } from "vitest";
import { Kind, SEA } from "../src/cells.ts";
import { QUALITY } from "../src/scene.ts";
import { outputPath, pixelsOf, savePng, stage } from "./shoot.ts";

/**
 * Plays the fire bench on dawn.node and keeps stills and clips of it in shots/generated/fire/: a
 * star lit woods, the front from the air, a crater break that holds, and a street lost.
 */
const WIDTH = 1600;
const HEIGHT = 900;
const STEP = 1 / 30;

type V3 = [number, number, number];
const LEAFY: number[] = [Kind.leaf, Kind.fir, Kind.birch, Kind.rust, Kind.frond];

async function play(frameTiming?: (began: number, recorded: number, completed: number) => void, [width, height] = [WIDTH, HEIGHT]) {
  const shot = await stage(width, height, { ...QUALITY.medium, light: true, fire: true, aim: false, frameTiming });
  const { loam } = shot;
  const { player, blocks, terrain, day } = loam;
  const light = loam.light!;
  const fire = loam.fire!;
  const notes: Record<string, unknown> = {};
  const log = (line: string) => ((notes.log ??= [] as string[]) as string[]).push(line);
  let recording: ReturnType<typeof spawn> | undefined;
  /** Puts the eye back each frame while held, so no wisp's ride or blast carries it off. */
  let held: (() => void) | undefined;
  const frames = async (count: number, dt = STEP) => {
    for (let n = 0; n < count; n++) {
      held?.();
      await shot.run(1, dt);
      if (recording) recording.stdin!.write(await pixelsOf(shot.root, shot.surface.texture));
    }
  };
  const until = async (done: () => boolean, most: number) => {
    for (let n = 0; n < most && !done(); n++) await frames(1);
    return done();
  };
  const record = (name: string) => {
    recording = spawn("ffmpeg", ["-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", `${WIDTH}x${HEIGHT}`, "-r", "30", "-i", "-", "-vf", "scale=1280:-2", "-c:v", "libx264", "-crf", "21", "-preset", "slow", "-pix_fmt", "yuv420p", outputPath(`fire/${name}.mp4`)]);
  };
  const stop = async () => {
    const done = recording!;
    recording = undefined;
    done.stdin!.end();
    await new Promise((resolve) => done.on("close", resolve));
  };
  const capture = async (name: string, extra?: Record<string, unknown>) => {
    savePng(`fire/${name}`, WIDTH, HEIGHT, await pixelsOf(shot.root, shot.surface.texture));
    notes[name] = { eye: player.eye.map((v) => Math.round(v)), hour: Number(day.hour.toFixed(2)), fire: fire.debug(), ...extra };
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
  const settle = async (count = 12) => {
    loam.settle();
    await frames(count, 1 / 60);
  };
  /** How much of the land within `reach` of a column, sampled `step` apart, is woods. */
  const woodsAround = (x: number, z: number, reach: number, step = 16) => {
    let woods = 0;
    let all = 0;
    for (let dz = -reach; dz <= reach; dz += step) {
      for (let dx = -reach; dx <= reach; dx += step) {
        const surface = terrain.surfaceAt(x + dx, z + dz);
        if (!surface) continue;
        all++;
        if (LEAFY.includes(surface.kind)) woods++;
      }
    }
    return all ? woods / all : 0;
  };
  const hold = (eye?: readonly number[]) => {
    if (!eye) return void (held = undefined);
    const [yaw, pitch] = [player.yaw, player.pitch];
    held = () => {
      player.velocity.fill(0);
      player.position.splice(0, 3, eye[0]!, eye[1]! - (player.eye[1] - player.position[1]), eye[2]!);
      player.face(yaw, pitch);
    };
  };
  return { shot, loam, light, fire, player, terrain, day, notes, log, frames, until, record, stop, capture, lookAt, groundAt, hoverAt, settle, woodsAround, hold,
    async finish() {
      if (recording) await stop();
      writeFileSync(outputPath("fire/notes.json"), JSON.stringify(notes, null, 1));
      shot.destroy();
    },
  };
}

const SITE = [2650, -3335] as const;
/** A lake district, where the generator raises ponds. */
const LAKES = [-3077, -4981] as const;
const WIND_WAY = [0.8, 0.6] as const;
const ACROSS = [-WIND_WAY[1], WIND_WAY[0]] as const;
const ahead = (from: readonly number[], along: number, across = 0): [number, number] => [from[0]! + WIND_WAY[0] * along + ACROSS[0] * across, from[1]! + WIND_WAY[1] * along + ACROSS[1] * across];

/** Sends the star into the woods at the site, by day once it lands; gives the strike's column and ground. */
async function strike(toy: Awaited<ReturnType<typeof play>>, prepare?: (at: [number, number, number]) => Promise<void>, choose?: () => [number, number], site: readonly number[] = SITE) {
  const { fire, light, day, log, frames, hoverAt, groundAt, settle } = toy;
  await hoverAt([site[0]!, 900, site[1]!]);
  await frames(40);
  await toy.until(() => toy.terrain.treeAt(site[0]! + 600, site[1]! + 600) !== undefined, 600);
  await frames(60);
  const [x, z] = choose?.() ?? [2554, -3431];
  const ground = groundAt(x, z);
  const at: [number, number, number] = [x, ground, z];
  log(`strike at ${at.join(",")}`);
  await prepare?.(at);
  light.star(at);
  await toy.until(() => fire.burning, 300);
  await frames(30);
  day.hour = 11;
  await settle();
  return at;
}

it("lights the woods and watches the front", async () => {
  const toy = await play();
  const { fire, day, log, capture, hoverAt, lookAt, groundAt, record, stop, settle, until } = toy;
  try {
    const at = await strike(toy);
    const [x, ground, z] = at;
    const look = ahead([x, z], 150);
    await hoverAt([x - WIND_WAY[0] * 140, ground + 320, z - WIND_WAY[1] * 140]);
    lookAt([look[0], ground, look[1]]);
    await settle();
    await capture("lit");
    // From across the wind and high, where the head's run downwind shows its length
    const side = ahead([x, z], 170, -460);
    await hoverAt([side[0], ground + 480, side[1]]);
    lookAt([look[0] + WIND_WAY[0] * 20, ground, look[1] + WIND_WAY[1] * 20]);
    await settle();
    fire.fast = true;
    await until(() => fire.debug().seconds >= 60, 4000);
    record(process.env.CLIP ?? "front-air-v2");
    for (const mark of [150, 300, 450, 600, 750, 900]) {
      await until(() => fire.debug().seconds >= mark, 4000);
      await capture(`front-${mark}`);
      log(`${mark}s: ${JSON.stringify(fire.debug())} ${JSON.stringify(await fire.shape())}`);
    }
    await stop();
    // Straight down from 1,000 up: the scar's shape, then the column from far off as a landmark
    const middle = ahead([x, z], 200);
    await hoverAt([middle[0], ground + 1000, middle[1]]);
    toy.player.face(0, -Math.PI / 2 + 0.01);
    await settle();
    await capture("front-top");
    const far = ahead([x, z], 250, -1500);
    await hoverAt([far[0], ground + 1000, far[1]]);
    const head = ahead([x, z], 330);
    lookAt([head[0], ground + 150, head[1]]);
    await settle();
    await capture("smoke-far");
    // The same front from the ridge at night: the highest ground upwind or across, 350 to 450 off
    let ridge: [number, number, number] = [x, ground, z];
    for (let turn = 0; turn < 24; turn++) {
      const angle = (turn / 24) * Math.PI * 2;
      const [dx, dz] = [Math.cos(angle), Math.sin(angle)];
      if (dx * WIND_WAY[0] + dz * WIND_WAY[1] > 0.3) continue;
      for (const off of [350, 400, 450]) {
        const [rx, rz] = [look[0] + dx * off, look[1] + dz * off];
        const high = toy.terrain.heightAt(rx, rz) ?? 0;
        if (high > ridge[1]) ridge = [rx, high, rz];
      }
    }
    log(`ridge at ${ridge.map(Math.round).join(",")}`);
    fire.fast = false;
    day.hour = 23.3;
    await hoverAt([ridge[0], ridge[1] + 40, ridge[2]]);
    lookAt([look[0], groundAt(look[0], look[1]) + 20, look[1]]);
    await settle(30);
    await capture("front-night", { ridge });
    // The scar behind the head at night, its coals still glowing
    const scar = ahead([x, z], 230);
    await hoverAt([scar[0] - WIND_WAY[0] * 90, groundAt(scar[0], scar[1]) + 110, scar[1] - WIND_WAY[1] * 90]);
    lookAt([scar[0], groundAt(scar[0], scar[1]), scar[1]]);
    await settle(30);
    await capture("scar-night");
  } finally {
    await toy.finish();
  }
}, 1_200_000);

it("paces the two fires", async () => {
  const toy = await play();
  const { fire, log, until } = toy;
  try {
    await strike(toy);
    fire.fast = true;
    for (const mark of [30, 60, 120, 240, 360, 480, 600]) {
      await until(() => fire.debug().seconds >= mark, 4000);
      log(`${mark}s: lit ${fire.debug().lit} out ${fire.debug().out} ${JSON.stringify(await fire.shape())}`);
    }
  } finally {
    await toy.finish();
  }
}, 1_200_000);

it("raises the head's plume over the valley", async () => {
  const toy = await play();
  const { fire, log, capture, hoverAt, lookAt, groundAt, settle, until } = toy;
  try {
    const at = await strike(toy);
    const [x, ground, z] = at;
    fire.fast = true;
    await until(() => fire.debug().seconds >= Number(process.env.PLUME_AT ?? 700), 4000);
    fire.fast = false;
    const shape = await fire.shape();
    log(`plume at ${JSON.stringify(shape)}`);
    const far = ahead([x, z], 250, -1500);
    await hoverAt([far[0], ground + 1000, far[1]]);
    const head = ahead([x, z], 330);
    lookAt([head[0], ground + 150, head[1]]);
    await settle(60);
    await capture(process.env.FAR ?? "smoke-far-v3");
    // From the scar 200 behind the head, at eye height, looking up the column
    const front = ahead([x, z], shape.ahead - 30);
    // A spot whose first 60 cells toward the column hold no trunk, so none stands in the eye's face
    const sky: V3 = [front[0], groundAt(front[0], front[1]) + 150, front[1]];
    const clearFrom = (cx: number, cz: number) => {
      const eye: V3 = [cx, groundAt(cx, cz) + 1.7, cz];
      const way = sky.map((value, n) => value - eye[n]!);
      const length = Math.hypot(...way);
      for (let along = 1; along < 60; along += 0.5) {
        const [px, py, pz] = eye.map((value, n) => value + (way[n]! / length) * along);
        for (const [dx, dz] of [[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]]) if (toy.loam.blocks.get(Math.floor(px! + dx!), Math.floor(py!), Math.floor(pz! + dz!)) !== 0) return false;
      }
      return true;
    };
    let stand = ahead([x, z], shape.ahead - 230, -40);
    await hoverAt([stand[0], groundAt(stand[0], stand[1]) + 1.7, stand[1]]);
    for (let n = 0; n < 64 && !clearFrom(...stand); n++) stand = ahead([x, z], shape.ahead - 230 + (n % 8) * 6 - 21, -60 + Math.floor(n / 8) * 8);
    log(`eye at ${stand.map(Math.round)}, clear ${clearFrom(...stand)}`);
    await hoverAt([stand[0], groundAt(stand[0], stand[1]) + 1.7, stand[1]]);
    lookAt(sky);
    await settle(60);
    await capture(process.env.EYE ?? "plume-eye");
  } finally {
    await toy.finish();
  }
}, 1_200_000);

it("holds the front at a crater break", async () => {
  const toy = await play();
  const { fire, log, frames, capture, hoverAt, lookAt, groundAt, record, stop, settle, until, loam } = toy;
  try {
    const at = await strike(toy);
    const [x, ground, z] = at;
    // A cut of charge craters across the head's way, 200 cells downwind, 180 long
    const cut: [number, number, number][] = [];
    for (let across = -90; across <= 90; across += 9) {
      const [cx, cz] = ahead([x, z], 200, across);
      cut.push([cx, groundAt(cx, cz), cz]);
    }
    // Flown along, as a player would, so each crater lands in the cells kept round the player
    for (const crater of cut) {
      await hoverAt([crater[0] - WIND_WAY[0] * 20, crater[1] + 30, crater[2] - WIND_WAY[1] * 20]);
      loam.blast([crater[0], groundAt(crater[0], crater[2]), crater[2]], 6);
      await frames(8);
    }
    await frames(30);
    lookAt(cut[Math.floor(cut.length / 2)]!);
    await capture("save-cut");
    log(`cut ${cut.length} craters from ${cut[0]!.map(Math.round)} to ${cut.at(-1)!.map(Math.round)}`);
    const middle = ahead([x, z], 200);
    await hoverAt([middle[0] - WIND_WAY[0] * 170, ground + 260, middle[1] - WIND_WAY[1] * 170]);
    lookAt([middle[0], ground, middle[1]]);
    await settle();
    fire.fast = true;
    await until(() => fire.debug().seconds >= 200, 4000);
    record("save");
    for (const mark of (process.env.MARKS ?? "400,600,800,950").split(",").map(Number)) {
      await until(() => fire.debug().seconds >= mark, 4000);
      await capture(`save-${mark}`);
      log(`${mark}s: ${JSON.stringify(fire.debug())}`);
    }
    await stop();
  } finally {
    await toy.finish();
  }
}, 1_200_000);

/** Lights the woods where they end downwind at open grass, raises a street there and hovers at its eye; gives the edge's middle. */
async function streetStrike(toy: Awaited<ReturnType<typeof play>>) {
  const { fire, log, frames, hoverAt, lookAt, groundAt } = toy;
  // The woods' share of a column's surroundings, from the groves read back
  const woodsOf = (px: number, pz: number) => {
    let [trees, all] = [0, 0];
    for (let dz = -24; dz <= 24; dz += 8) {
      for (let dx = -24; dx <= 24; dx += 8) {
        const tree = toy.terrain.treeAt(px + dx, pz + dz);
        if (tree === undefined) continue;
        all++;
        if (tree) trees++;
      }
    }
    return all ? trees / all : 0;
  };
  /** Where the woods end marching downwind from a column, between 150 and 260 out, through woods all the way. */
  const edgeFrom = (x: number, z: number) => {
    for (let out = 24; out < 300; out += 8) {
      const [px, pz] = ahead([x, z], out);
      const woods = woodsOf(px, pz);
      if (woods >= 0.15) continue;
      if (out < 130 || woodsOf(...ahead([x, z], out + 32)) >= 0.05) return undefined;
      // Open grass past the trees, not a pond's bed
      for (let along = out + 8; along <= out + 64; along += 8) {
        for (const across of [-32, 0, 32]) if (toy.terrain.surfaceAt(...ahead([x, z], along, across))?.kind !== Kind.grass) return undefined;
      }
      return ahead([x, z], out - 4);
    }
    return undefined;
  };
  let middle: [number, number] = [0, 0];
  const at = await strike(
    toy,
    async () => {
      const [sx, sz] = [middle[0] - ACROSS[0] * 16, middle[1] - ACROSS[1] * 16];
      fire.street(sx, sz, [ACROSS[0], ACROSS[1]]);
      await frames(30);
    },
    () => {
      log(`woods: ${[0, 100, 200, 300, 400].map((out) => woodsOf(...ahead([2554, -3431], out)).toFixed(2)).join(" ")}`);
      for (let ring = 0; ring <= 1400; ring += 64) {
        for (let turn = 0; turn < Math.max(1, ring / 16); turn++) {
          const angle = (turn / Math.max(1, ring / 16)) * Math.PI * 2;
          const [x, z] = [SITE[0] + Math.cos(angle) * ring, SITE[1] + Math.sin(angle) * ring];
          if (woodsOf(x, z) < 0.3) continue;
          const edge = edgeFrom(x, z);
          if (!edge) continue;
          middle = edge;
          log(`woods end ${Math.round(Math.hypot(edge[0] - x, edge[1] - z))} downwind of ${Math.round(x)},${Math.round(z)}`);
          return [Math.round(x), Math.round(z)];
        }
      }
      throw new Error("no woods ending downwind near the site");
    },
  );
  toy.day.hour = 11;
  if (!toy.loam.freezeHour()) toy.loam.freezeHour();
  log(`street: ${JSON.stringify(fire.houses.map((house) => house.min))}`);
  const [ex, ez] = ahead(middle, 55, 35);
  const eye: V3 = [ex, Math.max(groundAt(ex, ez), groundAt(middle[0], middle[1])) + 28, ez];
  await hoverAt(eye);
  lookAt([middle[0], groundAt(middle[0], middle[1]) + 4, middle[1]]);
  return { middle, at };
}

it("loses a street the fire reaches", async () => {
  const toy = await play();
  const { fire, log, frames, capture, record, stop, settle, until } = toy;
  try {
    await streetStrike(toy);
    await settle();
    await capture("street");
    fire.fast = true;
    await until(() => fire.debug().seconds >= 200, 4000);
    record(process.env.LOST ?? "lost-v3");
    await until(() => fire.houses.some((house) => house.caught), 6000);
    fire.fast = false;
    log(`caught at ${fire.debug().seconds}s`);
    await capture(`${process.env.LOST ?? "lost-v3"}-caught`);
    await until(() => fire.houses.every((house) => house.burnt >= 1), 9000);
    await frames(90);
    await capture(`${process.env.LOST ?? "lost-v3"}-footings`);
    log(`gone at ${fire.debug().seconds}s: ${JSON.stringify(fire.houses)}`);
    await stop();
  } finally {
    await toy.finish();
  }
}, 1_800_000);


it("saves the street with a break and a lane", async () => {
  const toy = await play();
  const { fire, log, frames, capture, hoverAt, groundAt, record, stop, settle, until, loam } = toy;
  try {
    const { middle, at } = await streetStrike(toy);
    const eye = loam.player.eye.slice() as V3;
    const [yaw, pitch] = [loam.player.yaw, loam.player.pitch];
    // A brushed lane along the woods' edge, upwind of the houses: the ground lowered a cell, its trees and fuel gone
    for (let across = -210; across <= 230; across += 6) {
      if ((across + 210) % 60 === 0) {
        const [hx, hz] = ahead(middle, -40, across + 30);
        await hoverAt([hx, groundAt(hx, hz) + 40, hz]);
      }
      for (const along of [-12, -22]) {
        const [px, pz] = ahead(middle, along, across);
        const py = groundAt(px, pz) - 1;
        loam.brushes.apply({ brush: "raise", target: { x: Math.round(px), y: py, z: Math.round(pz), nx: 0, ny: 1, nz: 0 }, radius: 6, strength: 0.5, inverse: true, kind: 0 });
        fire.clear([px, py, pz], 6);
      }
      await frames(2);
    }
    // A cut of charge craters across the head's way, in sight of the street
    const strikeAlong = (middle[0] - at[0]) * WIND_WAY[0] + (middle[1] - at[2]) * WIND_WAY[1];
    const breakAlong = -45;
    for (let across = -54; across <= 54; across += 9) {
      const [cx, cz] = ahead(middle, breakAlong, across);
      if ((across + 54) % 27 === 0) await hoverAt([cx - WIND_WAY[0] * 20, groundAt(cx, cz) + 30, cz - WIND_WAY[1] * 20]);
      loam.blast([cx, groundAt(cx, cz), cz], 6);
      await frames(8);
    }
    log(`lane from ${ahead(middle, -17, -210).map(Math.round)} to ${ahead(middle, -17, 230).map(Math.round)}, break ${Math.round(-breakAlong)} upwind of the edge, ${Math.round(strikeAlong)} from the strike`);
    await frames(90);
    await hoverAt(eye);
    loam.player.face(yaw, pitch);
    toy.hold(eye);
    await settle();
    await capture("saved-fight");
    fire.fast = true;
    await until(() => fire.debug().seconds >= 150, 4000);
    fire.fast = false;
    record("saved");
    // On until the burn stops growing: the fire held at the cut
    let cells = 0;
    for (let mark = 200; mark <= 700; mark += 50) {
      await until(() => !fire.burning || fire.debug().seconds >= mark, 3000);
      const shape = await fire.shape();
      log(`${mark}s: ${JSON.stringify(fire.debug().houses)} ${JSON.stringify(shape)}`);
      if (mark === 300) await capture("saved-flank");
      if (shape.cells === cells || !fire.burning) break;
      cells = shape.cells;
    }
    fire.fast = false;
    await frames(60);
    await capture("saved-end");
    log(`end at ${fire.debug().seconds}s: ${JSON.stringify(fire.houses)} ${JSON.stringify(await fire.shape())}`);
    await stop();
  } finally {
    await toy.finish();
  }
}, 2_400_000);

it("wets the front's way from a breached pond", async () => {
  const toy = await play();
  const { fire, log, frames, capture, hoverAt, lookAt, groundAt, record, stop, settle, until, loam, terrain } = toy;
  type Plan = { bank: [number, number]; level: number; way: [number, number]; wet: [number, number]; strike: [number, number]; score: number };
  const woodsOf = (x: number, z: number) => {
    let [trees, all] = [0, 0];
    for (let dz = -16; dz <= 16; dz += 8) {
      for (let dx = -16; dx <= 16; dx += 8) {
        const tree = terrain.treeAt(x + dx, z + dz);
        if (tree === undefined) continue;
        all++;
        if (tree) trees++;
      }
    }
    return all ? trees / all : 0;
  };
  const burnable = (x: number, z: number) => {
    const kind = terrain.surfaceAt(x, z)?.kind;
    return kind === Kind.grass || (kind !== undefined && LEAFY.includes(kind));
  };
  /** Raised ponds within `reach` of a point, as beds of sand above the sea gathered in squares of 64. */
  const pondsNear = (centre: readonly number[], reach: number, step: number) => {
    const ponds = new Map<string, { x: number; z: number; n: number; level: number }>();
    for (let z = centre[1]! - reach; z <= centre[1]! + reach; z += step) {
      for (let x = centre[0]! - reach; x <= centre[0]! + reach; x += step) {
        const surface = terrain.surfaceAt(x, z);
        if (!surface || surface.kind !== Kind.sand || surface.height <= SEA + 2) continue;
        const key = `${Math.floor(x / 64)},${Math.floor(z / 64)}`;
        const pond = ponds.get(key) ?? { x: 0, z: 0, n: 0, level: 0 };
        pond.x += x;
        pond.z += z;
        pond.n++;
        pond.level = Math.max(pond.level, surface.height);
        ponds.set(key, pond);
      }
    }
    return [...ponds.values()].map((pond) => ({ x: pond.x / pond.n, z: pond.z / pond.n, n: pond.n, level: pond.level }));
  };
  /** A pond's best breach: a bank facing across the wind, with wooded land falling away past it. */
  const planFor = (pond: { x: number; z: number; level: number }) => {
    let best: Plan | undefined;
    for (let turn = 0; turn < 32; turn++) {
      const angle = (turn / 32) * Math.PI * 2;
      const way: [number, number] = [Math.cos(angle), Math.sin(angle)];
      if (Math.abs(way[0] * WIND_WAY[0] + way[1] * WIND_WAY[1]) > 0.3) continue;
      let bank: [number, number] | undefined;
      for (let out = 4; out < 200; out += 4) {
        const [bx, bz] = [pond.x + way[0] * out, pond.z + way[1] * out];
        if (terrain.surfaceAt(bx, bz)?.kind !== Kind.sand) {
          bank = [bx, bz];
          break;
        }
      }
      if (!bank) continue;
      const bankHeight = terrain.heightAt(bank[0], bank[1]) ?? 0;
      const drop = bankHeight - (terrain.heightAt(bank[0] + way[0] * 60, bank[1] + way[1] * 60) ?? bankHeight);
      let fuel = 0;
      let woods = 0;
      for (let out = 20; out <= 100; out += 10) {
        if (burnable(bank[0] + way[0] * out, bank[1] + way[1] * out)) fuel++;
        woods += woodsOf(bank[0] + way[0] * out, bank[1] + way[1] * out);
      }
      if (bankHeight > pond.level + 8 || fuel < 7 || drop < 3) continue;
      const wet: [number, number] = [bank[0] + way[0] * 30, bank[1] + way[1] * 30];
      const strike: [number, number] = [Math.round(wet[0] - WIND_WAY[0] * 170), Math.round(wet[1] - WIND_WAY[1] * 170)];
      if (!burnable(...strike)) continue;
      const score = Math.min(drop, 20) + woods * 4 + woodsOf(...strike) * 6;
      if (!best || score > best.score) best = { bank, level: pond.level, way, wet, strike, score };
    }
    return best;
  };
  try {
    // A pond to breach, from the land read back about the lake district
    await hoverAt([LAKES[0], 900, LAKES[1]]);
    await until(() => terrain.treeAt(LAKES[0] + 600, LAKES[1] + 600) !== undefined, 600);
    await frames(60);
    const all = pondsNear(LAKES, 4000, 16).filter((pond) => pond.n >= 3);
    log(`raised ponds: ${all.length}`);
    const found = all
      .map((pond) => ({ pond, plan: planFor(pond) }))
      .filter((one) => one.plan)
      .sort((a, b) => b.plan!.score - a.plan!.score);
    log(`ponds with a breach: ${JSON.stringify(found.slice(0, 8).map(({ pond, plan }) => [Math.round(pond.x), Math.round(pond.z), pond.level, plan!.score.toFixed(1)]))}`);
    if (!found.length) throw new Error("no pond to breach near the site");
    const near = found[0]!.pond;
    let plan: Plan | undefined;
    await strike(
      toy,
      undefined,
      () => {
        // Planned again from the finer land about the pond
        const ponds = pondsNear([near.x, near.z], 300, 4).filter((pond) => pond.n >= 6);
        plan = ponds.map(planFor).filter((one) => one).sort((a, b) => b!.score - a!.score)[0] ?? found[0]!.plan;
        const { bank, level, way, strike } = plan!;
        log(`pond bed ${level}, bank ${bank.map(Math.round)} at ${terrain.heightAt(...bank)}, way ${way.map((v) => v.toFixed(2))}, ${terrain.heightAt(bank[0] + way[0] * 60, bank[1] + way[1] * 60)} 60 past; strike ${strike}`);
        return strike;
      },
      [near.x, near.z],
    );
    const { bank, way, wet } = plan!;
    toy.day.hour = 11;
    if (!loam.freezeHour()) loam.freezeHour();
    // Breached as a player would: a channel of charges from the pond out to where the land falls
    // below its surface, so the water spills down the slope
    const surface = plan!.level + (loam.fluid.waterAt(bank[0] - way[0] * 6, bank[1] - way[1] * 6) ?? 2);
    let reach = 4;
    while (reach < 90 && groundAt(bank[0] + way[0] * reach, bank[1] + way[1] * reach) > surface - 6) reach += 4;
    log(`channel ${reach + 6} long from the pond's surface at ${surface.toFixed(1)}`);
    for (let out = -4; out <= reach + 6; out += 5) {
      const [x, z] = [bank[0] + way[0] * out, bank[1] + way[1] * out];
      await hoverAt([x - way[0] * 14, groundAt(x, z) + 30, z - way[1] * 14]);
      loam.blast([x, groundAt(x, z), z], 6);
      await frames(6);
    }
    await hoverAt([bank[0] - way[0] * 10, groundAt(...bank) + 30, bank[1] - way[1] * 10]);
    lookAt([bank[0] + way[0] * 40, groundAt(...wet), bank[1] + way[1] * 40]);
    await settle();
    await capture("water-breach");
    // The water runs at its own pace while the fire comes on at its own
    for (let second = 20; second <= 120; second += 20) {
      await frames(600);
      log(`breach ${second}s: ${[0, 20, 40, 60, 80, 100].map((out) => (loam.fluid.waterAt(bank[0] + way[0] * out, bank[1] + way[1] * out) ?? -1).toFixed(2)).join(" ")}; ${JSON.stringify(await fire.shape())}`);
    }
    await capture("water-run");
    // Over the wet ground, close enough that the water's window holds it and the front
    const eye: V3 = [wet[0] - WIND_WAY[0] * 110 - way[0] * 30, groundAt(...wet) + 150, wet[1] - WIND_WAY[1] * 110 - way[1] * 30];
    await hoverAt(eye);
    lookAt([wet[0], groundAt(...wet), wet[1]]);
    await settle();
    fire.fast = true;
    record("water");
    for (const mark of [150, 300, 450, 600, 750]) {
      await until(() => fire.debug().seconds >= mark, 3000);
      log(`${mark}s: ${JSON.stringify(await fire.shape())}`);
      await capture(`water-${mark}`);
    }
    await stop();
    // Straight down over the water's run: the burn on either side, the wet ground between
    await hoverAt([wet[0], groundAt(...wet) + 320, wet[1]]);
    toy.player.face(0, -Math.PI / 2 + 0.01);
    await settle();
    await capture("water-top", { bank, way });
  } finally {
    await toy.finish();
  }
}, 1_800_000);

it("costs the fire", async () => {
  // Frames timed at 2560×1440 under a time hold: recorded is the CPU's part, completed adds the GPU's
  let times: [number, number][] = [];
  const toy = await play((began, recorded, completed) => times.push([recorded - began, completed - began]), [2560, 1440]);
  const { fire, log, frames, hoverAt, lookAt, until } = toy;
  try {
    const median = (values: number[]) => [...values].sort((a, b) => a - b)[Math.floor(values.length / 2)]!;
    const sample = async (label: string) => {
      await frames(60);
      times = [];
      await frames(300);
      log(`${label}: frame ${median(times.map((time) => time[1])).toFixed(2)} ms, CPU ${median(times.map((time) => time[0])).toFixed(2)} ms (medians of ${times.length})`);
    };
    const [x, ground, z] = [2554, 147, -3431];
    const views: [string, V3, V3][] = [
      ["front", [x - 112, ground + 320, z - 84], [x + 120, ground, z + 90]],
      ["side", [ahead([x, z], 170, -460)[0], ground + 480, ahead([x, z], 170, -460)[1]], [ahead([x, z], 170)[0], ground, ahead([x, z], 170)[1]]],
      ["far", [ahead([x, z], 250, -1500)[0], ground + 1000, ahead([x, z], 250, -1500)[1]], [ahead([x, z], 330)[0], ground + 150, ahead([x, z], 330)[1]]],
    ];
    const visit = async ([, eye, look]: [string, V3, V3]) => {
      await hoverAt(eye);
      lookAt(look);
    };
    toy.day.hour = 11;
    if (!toy.loam.freezeHour()) toy.loam.freezeHour();
    await hoverAt([SITE[0], 900, SITE[1]]);
    await until(() => toy.terrain.treeAt(SITE[0] + 600, SITE[1] + 600) !== undefined, 600);
    // QUICK times the smoke alone, where it costs most
    const quick = process.env.QUICK !== undefined;
    for (const view of quick ? [] : views) {
      await visit(view);
      await sample(`${view[0]}, no fire`);
    }
    await strike(toy);
    await visit(views[0]!);
    fire.fast = true;
    await until(() => fire.debug().seconds >= 450, 4000);
    fire.fast = false;
    // Under the head's column too, at eye height 200 behind it, where its puffs fill the view
    const shape = await fire.shape();
    const [hx, hz] = ahead([x, z], shape.ahead - 30);
    const [ux, uz] = ahead([x, z], shape.ahead - 230, -40);
    views.push(["under", [ux, toy.groundAt(ux, uz) + 1.7, uz], [hx, toy.groundAt(hx, hz) + 150, hz]]);
    for (const view of quick ? views.filter(([name]) => process.env.QUICK!.split(",").includes(name)) : views) {
      await visit(view);
      await sample(`${view[0]}, fire at ${Math.round(fire.debug().seconds)} s`);
      fire.smoke = false;
      await sample(`${view[0]}, fire at ${Math.round(fire.debug().seconds)} s, no smoke`);
      fire.smoke = true;
      // Its puffs back as they were: the column takes a puff's life to stand again
      await frames(Math.round(90 / STEP));
    }
  } finally {
    await toy.finish();
  }
}, 1_800_000);
