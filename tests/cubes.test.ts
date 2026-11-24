import { expect, test } from 'vitest';
import { KINDS, TINTS } from '../src/cubes.ts';
import { COLORS } from '../src/land.ts';

test("the HUD's cubes take the world's colours", () => {
  for (const kind of KINDS) expect(TINTS[kind].map((c) => c.toFixed(3))).toEqual([COLORS[kind]!.x, COLORS[kind]!.y, COLORS[kind]!.z].map((c) => c.toFixed(3)));
});
