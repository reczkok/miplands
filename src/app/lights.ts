import type { lighting, Owner, table } from '@typegpu/kit';
import type { Effects } from '../effects/effects.ts';
import * as torchesOf from '../effects/torches.ts';
import * as playerOf from '../sim/player.ts';
import type * as wispsOf from '../sim/wisps.ts';
import type { Blocks } from '../world/blocks.ts';
import { Kind } from '../world/cells.ts';
import * as sourcesOf from '../world/sources.ts';

type Lamp = table.RowId<typeof lighting.PointLight>;
type Vec3 = [number, number, number];

/** Placed torches are scanned this far around the player for their flames and sparks */
const TORCH_REACH = 96;
/** The nearest wisp lights the scene within this distance and sheds motes within `WISP_MOTES` */
const WISP_LIT = 65;
const WISP_MOTES = 85;

export interface Lit {
  readonly blocks: Blocks;
  readonly lamps: table.Table<typeof lighting.PointLight>;
  readonly effects: Effects;
  readonly torches: ReturnType<typeof torchesOf.create>;
  readonly wisps: ReturnType<typeof wispsOf.create>;
  readonly stream: sourcesOf.Hooks<Lamp>['stream'];
  readonly tell: (words: string) => void;
}

/**
 * Dynamic point lights: flickering placed torches with their flames and sparks, a torch held in
 * the hand, and the nearest wisp. Preallocated patches and scratch keep steady frames allocation-free
 */
export function create(own: Owner, { blocks, lamps, effects, torches, wisps, stream, tell }: Lit) {
  const torchWall = (cx: number, cy: number, cz: number) => {
    const k = blocks.get(cx, cy, cz);
    return k !== Kind.air && k !== Kind.lamp;
  };
  const torchPose = torchesOf.createTorchPose();
  const lampPatch = { position: torchPose.lightPos, intensity: 16, range: 22, color: torchPose.color };
  const lampCells = new Map<Lamp, Vec3>();
  const visibleTorches: Vec3[] = Array.from({ length: 64 }, () => [0, 0, 0]);
  const warmCells: Vec3[] = Array.from({ length: sourcesOf.LIGHTS }, () => [0, 0, 0]);
  const warmFlames: Vec3[] = Array.from({ length: sourcesOf.LIGHTS }, () => [0, 0, 0]);
  let warmCount = 0;
  let torchTime = 0;

  const sampleLamp = (cell: Vec3) => {
    torchesOf.sampleTorch(cell[0], cell[1], cell[2], torchTime, torchWall, torchPose);
    lampPatch.intensity = torchPose.intensity;
  };
  /** Flames at the spark tips of the warm torches nearest the player */
  const flare = () => {
    for (let i = 0; i < warmCount; i++) {
      const cell = warmCells[i]!;
      torchesOf.sampleTorch(cell[0], cell[1], cell[2], torchTime, torchWall, torchPose);
      const flame = warmFlames[i]!;
      flame[0] = torchPose.sparkPos[0];
      flame[1] = torchPose.sparkPos[1];
      flame[2] = torchPose.sparkPos[2];
    }
    effects.warm(warmFlames, warmCount);
  };

  /** Torches, springs and drains in the bricks */
  const sources = own(
    sourcesOf.create(blocks, {
      light: (position) => {
        const cell: Vec3 = [Math.floor(position[0]), Math.floor(position[1]), Math.floor(position[2])];
        sampleLamp(cell);
        const row = lamps.add(lampPatch);
        lampCells.set(row, cell);
        return row;
      },
      dark: (row) => {
        lampCells.delete(row);
        lamps.remove(row);
      },
      warm: (cells) => {
        warmCount = Math.min(cells.length, warmCells.length);
        for (let i = 0; i < warmCount; i++) {
          const from = cells[i]!;
          const to = warmCells[i]!;
          to[0] = from[0];
          to[1] = from[1];
          to[2] = from[2];
        }
        flare();
      },
      stream,
    }),
  );

  const heldPos: Vec3 = [0, 0, 0];
  const heldColor: Vec3 = [1, 0.59, 0.23];
  const heldPatch = { position: heldPos, color: heldColor, intensity: 4.8, range: 17 };
  let heldLight: Lamp | undefined;

  const wispColor: Vec3 = [0.42, 0.92, 1];
  const wispPatch = { position: [0, 0, 0] as readonly [number, number, number], color: wispColor, intensity: 10, range: 20 };
  const heading: [number, number] = [0, 0];
  const wispFlow = { gliding: false, heading };
  let wispLight: Lamp | undefined;
  let wispMoteSince = 0;

  return {
    sources,

    /**
     * Flies the wisps; a caught one boosts the player along a glide chain. The nearest lights the
     * scene, warming with the chain, and sheds motes. Returns the caught wisp
     */
    updateWisps(dt: number, time: number, player: playerOf.Player) {
      heading[0] = -Math.sin(player.yaw);
      heading[1] = -Math.cos(player.yaw);
      wispFlow.gliding = player.gliding;
      const caught = wisps.update(dt, player.position, wispFlow);
      if (caught) {
        const chain = wisps.chain;
        player.boost(1 + Math.min(4, chain - 1) * 0.12);
        const course = player.gliding ? player.velocity : playerOf.facing(player.yaw, 0).map((v) => v * 6);
        effects.caught(caught, player.eye, course, chain);
        if (chain >= 2) tell(`Glide chain ×${chain}`);
      }

      const near = wisps.nearest;
      if (near && near.distance < WISP_LIT) {
        const warm = Math.min(1, Math.max(0, (wisps.chain - 1) / 3));
        const fade = Math.min(1, (WISP_LIT - near.distance) / 18);
        const pulse = 0.85 + 0.15 * Math.sin(time * 3.1);
        wispColor[0] = 0.42 + warm * 0.58;
        wispColor[1] = 0.92 - warm * 0.14;
        wispColor[2] = 1.0 - warm * 0.62;
        wispPatch.position = near.position;
        wispPatch.intensity = 10 * fade * pulse;
        if (wispLight === undefined) wispLight = lamps.add(wispPatch);
        else lamps.write(wispLight, wispPatch);
      } else if (wispLight !== undefined) {
        lamps.remove(wispLight);
        wispLight = undefined;
      }
      if (near && near.distance < WISP_MOTES) {
        wispMoteSince += dt;
        if (wispMoteSince >= 0.22) {
          wispMoteSince = 0;
          const warm = Math.min(1, Math.max(0, (wisps.chain - 1) / 3));
          effects.burst(near.position, {
            count: 2,
            scatter: 1.5,
            color: [0.8 + warm * 2.4, 2.2 + warm * 0.2, 2.8 - warm * 1.6, 1],
            size: 0.09,
            life: 1.4,
          });
        }
      }
      return caught;
    },

    /**
     * Flickers placed torches and their flames, and while `holding`, lights the player from a torch
     * in the hand, pulled back to the eye when the hand would sit inside a wall
     */
    updateTorches(dt: number, time: number, at: readonly number[], eye: readonly number[], direction: readonly number[], holding: boolean) {
      torchTime = time;
      sources.update(dt, at);
      let visibleCount = 0;
      if (lampCells.size > 0) {
        const [tx, , tz] = at as Vec3;
        sources.lamps(
          Math.floor(tx - TORCH_REACH),
          Math.floor(tz - TORCH_REACH),
          Math.ceil(tx + TORCH_REACH),
          Math.ceil(tz + TORCH_REACH),
          (cx, cy, cz) => {
            if (visibleCount >= visibleTorches.length) return;
            const slot = visibleTorches[visibleCount++]!;
            slot[0] = cx;
            slot[1] = cy;
            slot[2] = cz;
          },
        );
      }
      torches.update(visibleTorches, visibleCount, torchWall, torchTime);
      // Iterating an empty map would still allocate its iterator
      if (lampCells.size > 0) {
        for (const [row, cell] of lampCells) {
          sampleLamp(cell);
          lamps.write(row, lampPatch);
        }
      }
      if (warmCount > 0) flare();

      if (holding) {
        const [dx, dy, dz] = direction as Vec3;
        const side = Math.hypot(dx, dz) || 1;
        const rx = -dz / side;
        const rz = dx / side;
        let hx = eye[0]! + dx * 0.2 + rx * 0.26;
        let hy = eye[1]! + dy * 0.14 - 0.18;
        let hz = eye[2]! + dz * 0.2 + rz * 0.26;
        if (torchWall(Math.floor(hx), Math.floor(hy), Math.floor(hz))) {
          hx = eye[0]!;
          hy = eye[1]! - 0.1;
          hz = eye[2]!;
        }
        heldPos[0] = hx;
        heldPos[1] = hy;
        heldPos[2] = hz;
        const breath = 0.65 * Math.sin(2.5 * torchTime + 0.4 * Math.sin(1.1 * torchTime)) + 0.35 * Math.sin(5.3 * torchTime);
        const warm = 0.5 + 0.5 * breath;
        heldPatch.intensity = 4.8 * (1 + 0.06 * breath);
        heldColor[1] = 0.56 + 0.05 * warm;
        heldColor[2] = 0.2 + 0.05 * warm;
        if (heldLight === undefined) heldLight = lamps.add(heldPatch);
        else lamps.write(heldLight, heldPatch);
      } else if (heldLight !== undefined) {
        lamps.remove(heldLight);
        heldLight = undefined;
      }
    },
  };
}
