import { d, tgpu } from 'typegpu';

/**
 * Per-invocation fragment scratch shared between `sky.ts` and `faces/material.ts` without
 * consuming any GPU bind group slot:
 * - `surfaceSun`: sun shadow × cloud share computed by `clouded` for the shaded surface, reused by
 *   near-ground mist and multi-bounce GI self-bounce cancellation (`< 0` when no surface ran).
 * - `bounceShare`: multi-bounce voxel GI blend weight (`0..1`) at the current terrain fragment,
 *   which fades out `sky.ts`'s analytical ground-bounce stand-in so outdoor walls are not lit twice.
 */
export const surfaceSun = tgpu.privateVar(d.f32, -1);
export const bounceShare = tgpu.privateVar(d.f32, 0);
