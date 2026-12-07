import { d, std, tgpu } from 'typegpu';

/** Selectable stained-glass cathedral jewel presets (plus live multi-colour Prism mosaic). */
export const STAIN_PRESETS = [
  { id: 'ruby', name: 'Ruby', hex: '#e01b32', rgb: [0.92, 0.02, 0.04] as const, prism: 0 },
  { id: 'amber', name: 'Amber', hex: '#f08a14', rgb: [0.96, 0.3, 0.01] as const, prism: 0 },
  { id: 'emerald', name: 'Emerald', hex: '#12b858', rgb: [0.02, 0.72, 0.12] as const, prism: 0 },
  { id: 'sapphire', name: 'Sapphire', hex: '#1c63ed', rgb: [0.02, 0.15, 0.96] as const, prism: 0 },
  { id: 'amethyst', name: 'Amethyst', hex: '#9828f0', rgb: [0.42, 0.03, 0.92] as const, prism: 0 },
  { id: 'prism', name: 'Prism', hex: 'prism', rgb: [0.92, 0.02, 0.04] as const, prism: 1 },
] as const;

/** Selectable architectural metal finishes for Studio Slot 3 (`Kind.gold`). */
export const METAL_PRESETS = [
  { id: 'gold', name: 'Gold', hex: '#d8a63c', rgb: [0.82, 0.56, 0.16] as const, rough: 0.19 },
  { id: 'iron', name: 'Iron', hex: '#aeb6c2', rgb: [0.66, 0.70, 0.76] as const, rough: 0.16 },
  { id: 'chrome', name: 'Chrome', hex: '#e2e8f0', rgb: [0.88, 0.90, 0.94] as const, rough: 0.06 },
  { id: 'copper', name: 'Copper', hex: '#d66e40', rgb: [0.84, 0.38, 0.19] as const, rough: 0.18 },
] as const;

const PRISM_PALETTE = tgpu.const(d.arrayOf(d.vec3f, 5), [
  d.vec3f(0.92, 0.02, 0.04),
  d.vec3f(0.96, 0.3, 0.01),
  d.vec3f(0.02, 0.72, 0.12),
  d.vec3f(0.02, 0.15, 0.96),
  d.vec3f(0.42, 0.03, 0.92),
]);

/** Evaluates a stained-glass cell's live jewel tint (`stain.w > 0.5` cycles cathedral Prism colours spatially). */
export const stainColorAt = (cell: d.v3i, stain: d.v4f) => {
  'use gpu';
  if (stain.w <= 0.5) return d.vec3f(stain.xyz);
  const s = cell.x + cell.y * 2 + cell.z;
  const idx = d.u32(((s % 5) + 5) % 5);
  return d.vec3f(PRISM_PALETTE.$[idx]);
};

/**
 * Filters direct or bounced radiance through stained-glass jewel transmittance: leaves unstained
 * `(1, 1, 1)` rays bit-identical, and blends luminance × stain so warm torchlight through cool
 * Sapphire/Emerald glass stays vivid and luminous instead of crushing near black.
 */
export const stainRadiance = (radiance: d.v3f, tint: d.v3f) => {
  'use gpu';
  if (tint.x >= 0.99 && tint.y >= 0.99 && tint.z >= 0.99) return d.vec3f(radiance);
  const luma = std.dot(radiance, d.vec3f(0.2126, 0.7152, 0.0722));
  return std.mix(radiance * tint, tint * (luma * 1.45), 0.78);
};
