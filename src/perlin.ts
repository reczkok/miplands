import { perlin2d } from '@typegpu/noise';
import { d, std } from 'typegpu';

/**
 * `perlin2d.sample` and `perlin2d.sampleWithGradient`, bit for bit, with the lattice's four corner
 * gradients read in one loop. Driver compilers inline every call, DXC worst, so the library's four
 * gradient calls wrote out the gradient's hashing four times at each sample, where this writes it
 * once. The corners go in the library's order, so the random generator's state after a sample is
 * the one it leaves. Each function holds its own loop: Metal rounded the land differently, in a
 * few cells in a million, where a helper returned the gradients.
 */
const quintic = (t: d.v2f) => {
  'use gpu';
  return t * t * t * (t * (t * 6 - 15) + 10);
};
const quinticDerivative = (t: d.v2f) => {
  'use gpu';
  return 30 * t * t * (t * (t - 2) + 1);
};

/** Perlin noise at a point, from about -0.7 to 0.7, as `perlin2d.sample` gives it. */
export const sample = (pos: d.v2f) => {
  'use gpu';
  const i = d.vec2i(std.floor(pos));
  const f = std.fract(pos);
  const u = quintic(f);
  let ga = d.vec2f();
  let gb = d.vec2f();
  let gc = d.vec2f();
  let gd = d.vec2f();
  for (let k = 0; k < 4; k++) {
    const g = perlin2d.getJunctionGradientSlot.$(i + d.vec2i(k & 1, k >> 1));
    if (k === 0) ga = d.vec2f(g);
    else if (k === 1) gb = d.vec2f(g);
    else if (k === 2) gc = d.vec2f(g);
    else gd = d.vec2f(g);
  }
  const va = std.dot(ga, f - d.vec2f(0, 0));
  const vb = std.dot(gb, f - d.vec2f(1, 0));
  const vc = std.dot(gc, f - d.vec2f(0, 1));
  const vd = std.dot(gd, f - d.vec2f(1, 1));
  return va + u.x * (vb - va) + u.y * (vc - va) + u.x * u.y * (va - vb - vc + vd);
};

/** Perlin noise at a point and its gradient, as `perlin2d.sampleWithGradient` gives them. */
export const sampleWithGradient = (pos: d.v2f) => {
  'use gpu';
  const i = d.vec2i(std.floor(pos));
  const f = std.fract(pos);
  const u = quintic(f);
  const du = quinticDerivative(f);
  let ga = d.vec2f();
  let gb = d.vec2f();
  let gc = d.vec2f();
  let gd = d.vec2f();
  for (let k = 0; k < 4; k++) {
    const g = perlin2d.getJunctionGradientSlot.$(i + d.vec2i(k & 1, k >> 1));
    if (k === 0) ga = d.vec2f(g);
    else if (k === 1) gb = d.vec2f(g);
    else if (k === 2) gc = d.vec2f(g);
    else gd = d.vec2f(g);
  }
  const va = std.dot(ga, f - d.vec2f(0, 0));
  const vb = std.dot(gb, f - d.vec2f(1, 0));
  const vc = std.dot(gc, f - d.vec2f(0, 1));
  const vd = std.dot(gd, f - d.vec2f(1, 1));
  const noise = va + u.x * (vb - va) + u.y * (vc - va) + u.x * u.y * (va - vb - vc + vd);
  const grad = ga + u.x * (gb - ga) + u.y * (gc - ga) + u.x * u.y * (ga - gb - gc + gd) + du * (u.yx * (va - vb - vc + vd) + d.vec2f(vb, vc) - va);
  return d.vec3f(noise, grad);
};
