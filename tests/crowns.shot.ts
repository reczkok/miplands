import { mkdirSync } from 'node:fs';
import { type TgpuBuffer } from 'typegpu';
import { expect, it } from 'vitest';
import { Kind, STOREYS, VOLUME } from '../src/cells.ts';
import { heightOf, leafy, treeOf } from '../src/land.ts';
import { FOV, nearFor } from '../src/scene.ts';
import { SPAN } from '../src/terrain.ts';
import { depthsOf, savePng, stage } from './shoot.ts';

// A recipe oak and a birch standing alone, from eye height 30, 22 and 14 cells off, at noon and at
// dusk: a crown's cut-out shows through its holes, never past a thick crown, and its light turns
// round it without a step. OUT names a folder to save the pictures in.
const [W, H] = [1280, 720];
const FOCAL = H / 2 / Math.tan(FOV / 2);
/** An oak alone on a lake's shore and a birch alone at the wood's edge, by their trunks, and a place between them. */
const TRUNKS = [
  [3828, -2764],
  [3725, -2779],
] as const;
const STAND = [3776, -2771] as const;
/** How far round a trunk its crown's leaf cells lie, in cells. */
const REACH = 9;
/**
 * Leaf cells a ray crosses for the crown to be thick: a crown shows through two leaf cells, the face
 * behind them whole, and a slanting ray crosses a third at a stepped edge with every face on the surface.
 */
const THICK = 4;
/** The share of rays through a thick crown that show past it, at most: 7–8 of 100k from 14 cells, grazing cells' edges. */
const SHUT = 2e-4;
/** Where the holes are open: from 14 cells, 7–11% of the rays through one leaf cell show the sky. */
const OPEN = { distance: 14, share: 0.04 };
/** The largest step in a crown's light over a quarter of a cell, as a share of the lighter side: 30% drawn, 83–86% at noon turning at a face's corner. */
const STEP = 0.35;
/** The light a step is a share of, at least, in 8-bit luma: on a crown darker than this, a step of a few levels is no seam. */
const DIM = 48;

it("shows through a lone crown's holes, never past a thick crown, and lights it round without a step", async () => {
  const shot = await stage(W, H);
  if (process.env.OUT) mkdirSync(`shots/${process.env.OUT}`, { recursive: true });
  const { root, loam } = shot;
  const { player, blocks, terrain } = loam;
  player.toggleFlying();
  player.position.splice(0, 3, STAND[0], 100, STAND[1]);
  for (let n = 0; n < 300 && !(blocks.ready && blocks.ground(Math.floor(STAND[0]), Math.floor(STAND[1])) > 0); n++) await shot.run(1);
  await shot.run(60);

  // The two trees off level 0's map, by their trunks
  const gpu = root.unwrap(terrain.maps as TgpuBuffer<never>);
  const staged = root.device.createBuffer({ size: SPAN * SPAN * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const encoder = root.device.createCommandEncoder();
  encoder.copyBufferToBuffer(gpu, 0, staged, 0, SPAN * SPAN * 4);
  root.device.queue.submit([encoder.finish()]);
  await staged.mapAsync(GPUMapMode.READ);
  const words = new Uint32Array(staged.getMappedRange().slice(0));
  staged.destroy();
  const origin = terrain.origins[0]!;
  const chosen = TRUNKS.map(([tx, tz]) => {
    for (let z = tz - 6; z <= tz + 6; z++) {
      for (let x = tx - 6; x <= tx + 6; x++) {
        const column = words[(z - origin.y) * SPAN + (x - origin.x)]!;
        const tree = treeOf(column);
        if (tree.tall > 0 && x + tree.offset.x === tx && z + tree.offset.y === tz) return { trunk: [tx, tz] as const, foot: heightOf(column) + tree.rise, leaf: tree.leaf, tall: tree.tall };
      }
    }
    throw new Error(`no tree at ${tx}, ${tz}`);
  });
  expect(chosen.map((tree) => tree.leaf)).toEqual([Kind.leaf, Kind.birch]);

  for (const tree of chosen) {
    // The crown's leaf cells, from the volume about its trunk
    player.position.splice(0, 3, tree.trunk[0], 100, tree.trunk[1]);
    for (let n = 0; n < 600 && !(blocks.ready && blocks.ground(tree.trunk[0], tree.trunk[1]) > 0); n++) await shot.run(1);
    await shot.run(4);
    const { origin: corner, voxels } = await terrain.volume.read();
    const lo = [tree.trunk[0] - REACH, tree.foot, tree.trunk[1] - REACH];
    const size = [REACH * 2 + 1, tree.tall + REACH, REACH * 2 + 1] as const;
    const leaves = new Uint8Array(size[0] * size[1] * size[2]);
    const [found, high, low] = [[0], [-Infinity, -Infinity, -Infinity], [Infinity, Infinity, Infinity]];
    for (let y = 0; y < size[1]; y++) {
      for (let z = 0; z < size[2]; z++) {
        for (let x = 0; x < size[0]; x++) {
          const at = [lo[0]! + x, lo[1]! + y, lo[2]! + z];
          const cell = at[0]! - corner.x + VOLUME * (at[2]! - corner.y + VOLUME * (at[1]! - corner.z));
          if (at[1]! - corner.z >= STOREYS || !leafy((voxels[cell >> 2]! >>> ((cell & 3) * 8)) & 0xff)) continue;
          leaves[x + size[0] * (z + size[2] * y)] = 1;
          found[0]!++;
          for (let k = 0; k < 3; k++) [low[k], high[k]] = [Math.min(low[k]!, at[k]!), Math.max(high[k]!, at[k]! + 1)];
        }
      }
    }
    expect(found[0], `${tree.leaf} leaves`).toBeGreaterThan(50);
    const leafAt = (x: number, y: number, z: number) => leaves[x - lo[0]! + size[0] * (z - lo[2]! + size[2] * (y - lo[1]!))] === 1;
    const mid = [0, 1, 2].map((k) => (low[k]! + high[k]!) / 2);

    // Looked at from the stand's side, the lit side and the shaded both in view
    const yaw = Math.atan2(STAND[0] - mid[0]!, STAND[1] - mid[2]!);
    for (const hour of [12, 18.4] as const) {
      loam.day.hour = hour;
      for (const distance of [30, 22, 14]) {
        const [x, z] = [mid[0]! + Math.sin(yaw) * distance, mid[2]! + Math.cos(yaw) * distance];
        // The volume about the place first, then the eye on its ground
        player.position.splice(0, 3, x, 100, z);
        for (let n = 0; n < 600 && !(blocks.ready && blocks.ground(Math.floor(x), Math.floor(z)) > 0); n++) await shot.run(1);
        const ground = blocks.ground(Math.floor(x), Math.floor(z)) + 1;
        const height = player.eye[1] - player.position[1]!;
        const pitch = Math.atan2(mid[1]! - (ground + height), distance);
        for (let n = 0; n < 90; n++) {
          player.position.splice(0, 3, x, ground, z);
          player.face(yaw, pitch);
          await shot.run(1, n < 60 ? 1 / 60 : 0);
        }
        const pixels = await shot.pixels();
        const depths = await depthsOf(root, root.unwrap(loam.screen.textures.depth)!);
        const eye = [x, ground + height, z];
        const near = nearFor(eye[1]! - (terrain.heightAt(x, z) ?? eye[1]!));
        const name = `${tree.leaf === Kind.birch ? 'birch' : 'oak'}-${hour}-${distance}`;
        if (process.env.OUT) savePng(`${process.env.OUT}/${name}`, W, H, pixels);

        // Each pixel's ray through the crown's cells: how many leaf cells it crosses, where it
        // leaves the last, and how far off the picture shows something
        const ahead = [-Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), -Math.cos(yaw) * Math.cos(pitch)];
        const right = [Math.cos(yaw), 0, -Math.sin(yaw)];
        const up = [right[1]! * ahead[2]! - right[2]! * ahead[1]!, right[2]! * ahead[0]! - right[0]! * ahead[2]!, right[0]! * ahead[1]! - right[1]! * ahead[0]!];
        const crossed = new Uint8Array(W * H);
        const leave = new Float32Array(W * H);
        const past = new Uint8Array(W * H);
        for (let py = 0; py < H; py++) {
          for (let px = 0; px < W; px++) {
            const [across, down] = [(px + 0.5 - W / 2) / FOCAL, (H / 2 - py - 0.5) / FOCAL];
            const ray = [0, 1, 2].map((k) => ahead[k]! + right[k]! * across + up[k]! * down);
            const length = Math.hypot(...ray);
            const step = ray.map((r) => r / length);
            let [t0, t1] = [0, Infinity];
            for (let k = 0; k < 3; k++) {
              const [a, b] = [(low[k]! - eye[k]!) / step[k]!, (high[k]! - eye[k]!) / step[k]!];
              [t0, t1] = [Math.max(t0, Math.min(a, b)), Math.min(t1, Math.max(a, b))];
            }
            if (t0 >= t1) continue;
            // Cell by cell through the crown's bounds
            const cell = [0, 1, 2].map((k) => Math.floor(eye[k]! + step[k]! * (t0 + 1e-4)));
            const sign = step.map((s) => (s > 0 ? 1 : -1));
            const next = [0, 1, 2].map((k) => (cell[k]! + (sign[k]! > 0 ? 1 : 0) - eye[k]!) / step[k]!);
            const delta = step.map((s) => Math.abs(1 / s));
            let [t, count, last] = [t0, 0, 0];
            while (t < t1) {
              const k = next[0]! < next[1]! ? (next[0]! < next[2]! ? 0 : 2) : next[1]! < next[2]! ? 1 : 2;
              if (leafAt(cell[0]!, cell[1]!, cell[2]!)) [count, last] = [count + 1, next[k]!];
              t = next[k]!;
              next[k] = next[k]! + delta[k]!;
              cell[k] = cell[k]! + sign[k]!;
            }
            const at = py * W + px;
            crossed[at] = Math.min(count, 255);
            leave[at] = last;
            const shown = ((40000 * near) / ((40000 - near) * depths[at]! + near)) * length;
            past[at] = count > 0 && shown > last + 0.75 ? (depths[at] === 0 ? 2 : 1) : 0;
          }
        }
        // Through its surface, one leaf cell, the sky in its holes; through its thick, nothing past it
        let [edge, sky, thick, through] = [0, 0, 0, 0];
        for (let at = 0; at < W * H; at++) {
          if (crossed[at] === 1) [edge, sky] = [edge + 1, sky + (past[at] === 2 ? 1 : 0)];
          if (crossed[at]! >= THICK) [thick, through] = [thick + 1, through + (past[at] ? 1 : 0)];
        }

        // Seam: over the crown's middle rows, the mean light of each column the crown fills, a quarter of a cell apart
        const crown = (at: number) => crossed[at]! > 0 && !past[at];
        let [top, bottom] = [H, 0];
        for (let at = 0; at < W * H; at++) if (crossed[at]! > 0) [top, bottom] = [Math.min(top, Math.floor(at / W)), Math.max(bottom, Math.floor(at / W))];
        const means: (number | undefined)[] = [];
        for (let px = 0; px < W; px++) {
          let [sum, count, all] = [0, 0, 0];
          for (let py = Math.floor(top + 0.35 * (bottom - top)); py < top + 0.7 * (bottom - top); py++) {
            all++;
            const at = py * W + px;
            if (!crown(at)) continue;
            sum += 0.2126 * pixels[at * 4]! + 0.7152 * pixels[at * 4 + 1]! + 0.0722 * pixels[at * 4 + 2]!;
            count++;
          }
          means.push(count > 0.85 * all && all > 0 ? sum / count : undefined);
        }
        const quarter = Math.max(1, Math.round(FOCAL / Math.hypot(distance, mid[1]! - eye[1]!) / 4));
        let step = 0;
        for (let px = 0; px + quarter < W; px++) {
          const [a, b] = [means[px], means[px + quarter]];
          if (a !== undefined && b !== undefined) step = Math.max(step, Math.abs(a - b) / Math.max(a, b, DIM));
        }
        console.log(`${name}: sky through ${((sky / edge) * 100).toFixed(1)}% of ${edge} edge rays; ${through} of ${thick} thick rays through; step ${(step * 100).toFixed(1)}% in a quarter cell`);
        if (distance === OPEN.distance) expect.soft(sky / edge, name).toBeGreaterThanOrEqual(OPEN.share);
        expect.soft(through / thick, name).toBeLessThanOrEqual(SHUT);
        expect.soft(step, name).toBeLessThanOrEqual(STEP);
      }
    }
  }
  shot.destroy();
}, 600_000);
