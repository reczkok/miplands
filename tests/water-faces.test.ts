import { expect, it } from 'vitest';
import * as fluid from '../src/water/fluid.ts';
import { AWAKE } from '../src/terrain/terrain.ts';

it('encodes face kinds separately from their awake indices', () => {
  expect(fluid).toHaveProperty('FACE');
  const { FACE, faceKind, faceIndex, tileFace } = fluid;
  const kinds = [FACE.tile, FACE.window, FACE.sea, FACE.held, FACE.sealed];
  expect(new Set(kinds).size).toBe(kinds.length);
  for (let index = 0; index < AWAKE; index++) {
    const face = tileFace(index);
    expect(faceKind(face)).toBe(FACE.tile);
    expect(faceIndex(face)).toBe(index);
  }
  for (const kind of kinds.slice(1)) {
    expect(faceKind(kind << 24)).toBe(kind);
    expect(faceIndex(kind << 24)).toBe(0);
  }
});
