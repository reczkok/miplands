import { expect, it } from 'vitest';
import { UPSCALE } from '../src/app/scene.ts';
import { VIEWS } from '../src/app/views.ts';
import { restOf, settled } from './fixtures/far-land.ts';

/**
 * At each factor TAA offers, the most far land at rest may change: vista within this many times
 * factor 1's, glide at most this share.
 */
const [VISTA, GLIDE_REST] = [1.25, 0.001] as const;

/**
 * The far land at rest at full size and drawn `UPSCALE` times smaller: vista 0.20 and 0.20%, glide
 * 0.046 and 0.067% when the limits were set.
 */
it('keeps the far land still at every factor', async () => {
  for (const name of ['vista', 'glide']) {
    let first = 0;
    for (const factor of [1, UPSCALE]) {
      const { shot, step, mask } = await settled(
        VIEWS.find((view) => view.name === name)!,
        factor,
      );
      const rest = await restOf(() => shot.pixels(), step, mask);
      shot.destroy();
      if (factor === 1) first = rest;
      if (name === 'vista') expect(rest, `vista at ${factor}`).toBeLessThanOrEqual(first * VISTA);
      else expect(rest, `glide at ${factor}`).toBeLessThanOrEqual(GLIDE_REST);
    }
  }
}, 1_800_000);
