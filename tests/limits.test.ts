import { expect, it } from 'vitest';
import { Kind } from '../src/world/cells.ts';
import { FACES } from '../src/tools/ghost.ts';
import { BENCH, farBoxesOf, libraryOf, TEMPLATES, treeTemplateOf, treeWordOf } from '../src/world/recipes.ts';
import { WIDEST } from '../src/world/rules.ts';

it("names every template of the library in a tree's word", () => {
  const { templates } = libraryOf(BENCH);
  expect(templates.length).toBeLessThanOrEqual(TEMPLATES);
  expect(treeTemplateOf(treeWordOf(templates.length - 1, 7, Kind.rust))).toBe(templates.length - 1);
});

it('bakes the far boxes of a crown whose clusters all keep a box of their own', () => {
  const cluster = (x: number, apart: boolean) => ({
    centre: [x, 20, 0] as [number, number, number],
    half: [2, 2, 2] as [number, number, number],
    box: false,
    kind: Kind.leaf,
    apart,
  });
  const apart = [cluster(0, true), cluster(8, true)];
  const boxes = (far: ReturnType<typeof farBoxesOf>['near']) => far.map(({ centre, half }) => [...centre, ...half]);
  const all = farBoxesOf(apart);
  expect(boxes(all.near)).toEqual(apart.map(({ centre, half }) => [...centre, ...half]));
  expect(boxes(all.farthest)).toEqual(boxes(all.near));
  // With a cluster left to gather, the farthest rings add one box round the rest
  expect(farBoxesOf([...apart, cluster(16, false)]).farthest).toHaveLength(3);
});

it("holds the water brush's ghost sheets in the ghost's list, a top and a bottom over each column of its widest square", () => {
  // The sculpt brushes' faces past the list are walked, so only the sheets need the room
  expect(2 * (2 * WIDEST + 1) ** 2).toBeLessThanOrEqual(FACES);
});
