import { d, tgpu } from 'typegpu';

/**
 * Per-invocation fragment scratch shared between `sky.ts` and `faces/material.ts` without
 * consuming any GPU bind group slot:
 * - `surfaceSun`: sun shadow × cloud share computed by `clouded` for the shaded surface, reused by
 *   near-ground mist and multi-bounce GI self-bounce cancellation (`< 0` when no surface ran).
 * - `bounceShare`: multi-bounce voxel GI blend weight (`0..1`) at the current terrain fragment,
 *   which fades out `sky.ts`'s analytical ground-bounce stand-in so outdoor walls are not lit twice.
 * - `lightTint`: stained-glass RGB filter + exact voxel visibility `(tint.rgb, vis)` carried from
 *   `clearTintTo` (`pointReach` / sun check) into `shading.reflect` so torches and sunbeams
 *   crossing `Kind.stained` cast coloured light with zero leakage through 1-block solid walls.
 */
export const surfaceSun = tgpu.privateVar(d.f32, -1);
export const bounceShare = tgpu.privateVar(d.f32, 0);
export const lightTint = tgpu.privateVar(d.vec4f, d.vec4f(1, 1, 1, 1));
