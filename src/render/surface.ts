import { d, tgpu } from 'typegpu';

/**
 * Per-fragment scratch shared by `sky.ts` and `faces/material.ts` without extra bindings:
 * - `surfaceSun`: sun shadow × cloud share from `clouded`, reused by near mist and GI self-bounce cancellation
 * - `bounceShare`: multi-bounce GI weight (`0..1`) that fades out `sky.ts`'s analytical ground bounce
 * - `lightTint`: stained-glass `(rgb, vis)` from `pointReach` to `stainedReflect`
 * - `sunFace`: `(facing.xyz, mode)` for the first `stainedReflect` call (`sun`): `1` seals solid leaks, `2` traces stain
 */
export const surfaceSun = tgpu.privateVar(d.f32, -1);
export const bounceShare = tgpu.privateVar(d.f32);
export const lightTint = tgpu.privateVar(d.vec4f, d.vec4f(1));
export const sunFace = tgpu.privateVar(d.vec4f);
