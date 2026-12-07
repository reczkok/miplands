import { d, tgpu } from 'typegpu';

/**
 * Per-invocation fragment scratch shared between `sky.ts` and `faces/material.ts` without extra bindings:
 * - `surfaceSun`: sun shadow × cloud share from `clouded`, reused by near mist and GI self-bounce cancellation
 * - `bounceShare`: multi-bounce GI weight (`0..1`), fading out `sky.ts`'s analytical ground bounce
 * - `lightTint`: stained-glass `(rgb, vis)` passed from `pointReach` into `stainedReflect`
 * - `sunFace`: `(facing.xyz, mode)` for the first `stainedReflect` call (`sun`): `1` solid-leak seal, `2` stained trace
 */
export const surfaceSun = tgpu.privateVar(d.f32, -1);
export const bounceShare = tgpu.privateVar(d.f32, 0);
export const lightTint = tgpu.privateVar(d.vec4f, d.vec4f(1, 1, 1, 1));
export const sunFace = tgpu.privateVar(d.vec4f, d.vec4f());
