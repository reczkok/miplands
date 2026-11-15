import { mkdirSync } from 'node:fs';
import { d, tgpu, type TgpuBuffer } from 'typegpu';
import { expect, it } from 'vitest';
import { Kind } from '../src/cells.ts';
import { heightOf, shapeBox, treeOf, turnOf } from '../src/land.ts';
import { FOV, nearFor } from '../src/scene.ts';
import { SPAN } from '../src/terrain.ts';
import { depthsOf, savePng, stage } from './shoot.ts';

// A broadleaf and a birch standing alone, from eye height 30, 22 and 14 cells off, at noon and at
// dusk: a crown as drawn covers its blocks, nothing seen through them, and its light turns round
// it without a step. OUT names a folder to save the pictures in.
const [W, H] = [1280, 720];
const FOCAL = H / 2 / Math.tan(FOV / 2);
/** A broadleaf alone on a lake's shore and a birch alone at the wood's edge, by their trunks, and a place between them. */
const TRUNKS = [
  [3828, -2764],
  [3725, -2779],
] as const;
const STAND = [3776, -2771] as const;
/** The share of a crown's blocks' pixels the picture shows past them, at most: 1.5% drawn, 5.6–20% hollow. */
const SEEN_THROUGH = 0.025;
/**
 * The largest step in a crown's light over a quarter of a cell from 22 cells and further, as a share
 * of the lighter side: 25% drawn round, 83–86% at noon turning at a face's corner. Nearer, the
 * sprays' own leaves make steps.
 */
const STEP = 0.35;

it("draws a lone crown's blocks whole and lights it round without a step", async () => {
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
    const turn = tgpu['~unstable'].simulate(() => turnOf(d.vec2i(...tree.trunk))).value;
    const boxes = [1, 2, 3, 4].map((n) => {
      const { low, size } = shapeBox(tree.leaf, tree.tall, turn, n);
      const from = [tree.trunk[0] + low.x, tree.foot + low.y, tree.trunk[1] + low.z];
      return { from, to: [from[0]! + size.x, from[1]! + size.y, from[2]! + size.z] };
    });
    const mid = [0, 1, 2].map((k) => (Math.min(...boxes.map((b) => b.from[k]!)) + Math.max(...boxes.map((b) => b.to[k]!))) / 2);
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
        const name = `${tree.leaf === Kind.birch ? 'birch' : 'broadleaf'}-${hour}-${distance}`;
        if (process.env.OUT) savePng(`${process.env.OUT}/${name}`, W, H, pixels);

        // Each pixel's ray through the crown's blocks: where it enters them, leaves them, and what the picture shows
        const ahead = [-Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), -Math.cos(yaw) * Math.cos(pitch)];
        const right = [Math.cos(yaw), 0, -Math.sin(yaw)];
        const up = [right[1]! * ahead[2]! - right[2]! * ahead[1]!, right[2]! * ahead[0]! - right[0]! * ahead[2]!, right[0]! * ahead[1]! - right[1]! * ahead[0]!];
        const enter = new Float32Array(W * H).fill(Infinity);
        const leave = new Float32Array(W * H).fill(-Infinity);
        const shown = new Float32Array(W * H);
        for (let py = 0; py < H; py++) {
          for (let px = 0; px < W; px++) {
            const [across, down] = [(px + 0.5 - W / 2) / FOCAL, (H / 2 - py - 0.5) / FOCAL];
            const ray = [0, 1, 2].map((k) => ahead[k]! + right[k]! * across + up[k]! * down);
            const length = Math.hypot(...ray);
            const at = py * W + px;
            shown[at] = ((40000 * near) / ((40000 - near) * depths[at]! + near)) * length;
            for (const box of boxes) {
              let [t0, t1] = [0, Infinity];
              for (let k = 0; k < 3; k++) {
                const step = ray[k]! / length;
                const [a, b] = [(box.from[k]! - eye[k]!) / step, (box.to[k]! - eye[k]!) / step];
                [t0, t1] = [Math.max(t0, Math.min(a, b)), Math.min(t1, Math.max(a, b))];
              }
              if (t0 < t1) [enter[at], leave[at]] = [Math.min(enter[at]!, t0), Math.max(leave[at]!, t1)];
            }
          }
        }
        // See-through: pixels well inside the blocks' outline showing land past them
        let [inside, through] = [0, 0];
        for (let py = 1; py < H - 1; py++) {
          for (let px = 1; px < W - 1; px++) {
            const at = py * W + px;
            if (![at, at - 1, at + 1, at - W, at + W].every((k) => Number.isFinite(enter[k]!))) continue;
            inside++;
            if (shown[at]! > leave[at]! + 0.75) through++;
          }
        }
        // Seam: over the crown's middle rows, the mean light of each column the crown fills, a quarter of a cell apart
        const crown = (at: number) => Number.isFinite(enter[at]!) && shown[at]! < leave[at]! + 0.75;
        const rows = [] as number[];
        for (let at = 0; at < W * H; at++) if (Number.isFinite(enter[at]!)) rows.push(Math.floor(at / W));
        const [top, bottom] = [Math.min(...rows), Math.max(...rows)];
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
          if (a !== undefined && b !== undefined) step = Math.max(step, Math.abs(a - b) / Math.max(a, b, 1e-3));
        }
        const seen = through / inside;
        console.log(`${name}: seen through ${(seen * 100).toFixed(2)}% of ${inside} px; step ${(step * 100).toFixed(1)}% in a quarter cell`);
        expect.soft(inside, name).toBeGreaterThan(500);
        expect.soft(seen, name).toBeLessThanOrEqual(SEEN_THROUGH);
        if (distance >= 22) expect.soft(step, name).toBeLessThanOrEqual(STEP);
      }
    }
  }
  shot.destroy();
}, 600_000);
