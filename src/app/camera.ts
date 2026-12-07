import type { cameras } from '@typegpu/kit';
import { mat4 } from 'wgpu-matrix';
import * as playerOf from '../sim/player.ts';
import { NEAR } from '../world/cells.ts';

export const FOV = 1.05;
export const FAR = 40000;
/** FOV widening in radians at full glide speed, ramped between the `RUSHING` speeds */
const RUSH = 0.3;
const RUSHING = [12, 55] as const;
/** Radians */
const TUCK_NARROWS = 0.16;
/** FOV kick when a caught wisp's surge starts, on wings and on foot */
const KICK = [0.34, 0.12] as const;
/** Radians */
const SPRINT_WIDENS = 0.12;
/** Glide camera roll per radian per second of turn, and its cap */
const BANK = 0.14;
const BANKED = 0.4;
/** Push the near plane out with height over the land so far ranges keep depth precision */
const NEAR_PER_HEIGHT = 0.02;
const NEAR_MOST = 3;

export const nearFor = (clearance: number) => Math.min(NEAR_MOST, Math.max(NEAR, clearance * NEAR_PER_HEIGHT));

/** First-person view at the player's eye, widening with glide speed and banking into turns; vectors are written in place */
export function create(view: cameras.CustomCamera) {
  const eye: [number, number, number] = [0, 0, 0];
  const ahead = [0, 0, 0];
  const direction: [number, number, number] = [0, 0, 0];
  const up = [0, 1, 0];
  const projection = mat4.create();
  const looking = mat4.create();
  const viewProjection = mat4.create();
  let fov = FOV;
  let roll = 0;
  let near = NEAR;

  return {
    eye,
    direction,
    viewProjection,
    get fov() {
      return fov;
    },
    get near() {
      return near;
    },

    place(player: playerOf.Player) {
      for (let n = 0; n < 3; n++) eye[n] = player.position[n]! + (n === 1 ? player.eyeHeight : 0);
    },
    /** Bobs only the view; the aim stays still */
    bob(player: playerOf.Player) {
      const [aside, lift] = player.bob;
      eye[0] += aside * Math.cos(player.yaw);
      eye[1] += lift;
      eye[2] -= aside * Math.sin(player.yaw);
    },

    /** Eases the FOV and roll towards the player's motion; a caught wisp snaps the FOV kick in */
    aim(player: playerOf.Player, caught: boolean, dt: number) {
      const { gliding, velocity } = player;
      const speed = gliding ? Math.hypot(velocity[0]!, velocity[1]!, velocity[2]!) : 0;
      const rush = Math.min(1, Math.max(0, (speed - RUSHING[0]) / (RUSHING[1] - RUSHING[0])));
      const kick = player.surge * (gliding ? KICK[0] : KICK[1]);
      fov +=
        (FOV + RUSH * rush + kick + SPRINT_WIDENS * Number(player.sprinting) - TUCK_NARROWS * player.tuck - 0.04 * player.flare - fov) *
        (1 - Math.exp(-(caught ? 30 : 3) * dt));
      const bank = gliding ? Math.max(-BANKED, Math.min(BANKED, -player.turning * BANK)) : 0;
      roll += (bank - roll) * (1 - Math.exp(-4 * dt));
      const [dx, dy, dz] = playerOf.facing(player.yaw, player.pitch, direction);
      // Up leans towards the view's right as the camera banks right
      const side = Math.hypot(dx, dz) || 1;
      const lean = Math.sin(roll);
      up[0] = (-dz / side) * lean;
      up[1] = Math.cos(roll);
      up[2] = (dx / side) * lean;
      ahead[0] = eye[0] + dx;
      ahead[1] = eye[1] + dy;
      ahead[2] = eye[2] + dz;
    },

    /** Writes the reverse-Z view, its near plane pushed out with the eye's height over `ground` */
    project(ground: number | undefined, aspect: number) {
      near = nearFor(eye[1] - (ground ?? eye[1]));
      mat4.perspectiveReverseZ(fov, aspect, near, FAR, projection);
      mat4.lookAt(eye, ahead, up, looking);
      view.write(looking, projection);
      mat4.multiply(projection, looking, viewProjection);
    },
  };
}
