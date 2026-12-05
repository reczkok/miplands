import { expect, test } from 'vitest';
import { LEVELS } from '../src/terrain/terrain.ts';
import { kindOf, kindWord, RUN_FIELDS } from '../src/water/water.ts';

test("a run's kind word gives back its cells, level and shelf, and its fields never overlap", () => {
  const { cells, levelAt, levels, shelf } = RUN_FIELDS;
  expect(cells & (levels << levelAt)).toBe(0);
  expect((cells | (levels << levelAt)) & shelf).toBe(0);
  expect(LEVELS - 1).toBeLessThanOrEqual(levels);
  for (let level = 0; level < LEVELS; level++) {
    for (const length of [1, 2, 31, 32, 64]) {
      for (const shelved of [false, true]) {
        expect(kindOf(kindWord(length, level, shelved))).toEqual({ cells: length, level, shelf: shelved });
      }
    }
  }
});
