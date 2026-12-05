/**
 * The HUD's texel in CSS pixels: 2 on a screen up to 1280 by 720, a whole multiple of 2 on a screen
 * that holds that frame two or more times over, so every sprite, keycap and glyph keeps its look.
 */
export const texel = () => 2 * Math.max(1, Math.floor(Math.min(innerWidth / 1280, innerHeight / 720)));
