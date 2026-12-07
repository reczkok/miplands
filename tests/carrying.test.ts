import { expect, it } from 'vitest';
import { Kind } from '../src/world/cells.ts';
import { BENCH, HELD, joined, libraryOf, type Mass, rowOf } from '../src/world/recipes.ts';

type V3 = [number, number, number];
type Box = { low: V3; high: V3 };
/** The cells whose middles lie inside `box`, the middle cell across where it is thinner than one. */
const cellsOf = ({ low, high }: Box) => {
  const range = [0, 1, 2].map((k) => {
    const [first, last] = [Math.floor(low[k]! - 0.5) + 1, Math.ceil(high[k]! - 0.5) - 1];
    return first <= last ? [first, last] : [Math.floor((low[k]! + high[k]!) / 2), Math.floor((low[k]! + high[k]!) / 2)];
  });
  const cells: V3[] = [];
  for (let y = range[1]![0]!; y <= range[1]![1]!; y++)
    for (let z = range[2]![0]!; z <= range[2]![1]!; z++) for (let x = range[0]![0]!; x <= range[0]![1]!; x++) cells.push([x, y, z]);
  return cells;
};
/** Whether wood `box` reaches into one of `mass`'s cells. */
const enters = (box: Box, mass: Mass) =>
  cellsOf(box).some((cell) => mass.boxes.some(({ low, high }) => cell.every((v, k) => v >= low[k]! && v < high[k]!)));
/** Thin wood as a ring past the finest draws it, a cell across. */
const celled = ({ low, high }: Box): Box => {
  const narrow = [0, 1, 2].map((k) => high[k]! - low[k]! < 1);
  const middle = [0, 1, 2].map((k) => Math.floor((low[k]! + high[k]!) / 2));
  return { low: low.map((v, k) => (narrow[k] ? middle[k]! : v)) as V3, high: high.map((v, k) => (narrow[k] ? middle[k]! + 1 : v)) as V3 };
};

/**
 * The indices of the `masses` no wood holds: wood joined to wood from the ground that reaches into
 * the mass by `holds`. Leaves hold nothing, but a palm's frond leaves the one beside them.
 */
const floating = (wood: Box[], masses: Mass[], holds: (box: Box, mass: Mass) => boolean) => {
  const held = wood.map((box) => box.low[1] <= 0);
  const chained = masses.map(() => false);
  for (let grew = true; grew;) {
    grew = false;
    for (const [n, box] of wood.entries()) {
      if (held[n] || !wood.some((other, m) => held[m] && joined(box, other))) continue;
      held[n] = grew = true;
    }
    for (const [n, mass] of masses.entries()) {
      if (!mass.chained || chained[n]) continue;
      const reach = (box: Box) => mass.boxes.some((own) => joined(own, box));
      if (wood.some((box, m) => held[m] && reach(box)) || masses.some((other, m) => chained[m] && other.boxes.some(reach)))
        chained[n] = grew = true;
    }
  }
  return masses.flatMap((mass, n) =>
    mass.chained ? (chained[n] ? [] : [n]) : wood.some((box, m) => held[m] && holds(box, mass)) ? [] : [n],
  );
};

/**
 * The indices of the `masses` that stand apart from what a world tree's ring draws: its wood and
 * leaves joined face to face from the ground, the wood hidden where the ring's leaves stand.
 */
const apart = (wood: Box[], masses: Mass[]) => {
  const pieces = [...wood.map((box) => ({ boxes: [box], chained: false })), ...masses];
  const faced = (x: Box, y: Box) => {
    const overlaps = [0, 1, 2].map((k) => Math.min(x.high[k]!, y.high[k]!) - Math.max(x.low[k]!, y.low[k]!));
    return overlaps.every((o) => o >= 0) && overlaps.filter((o) => o > 0).length >= 2;
  };
  // Leaning wood and a palm's fronds step corner to corner; other leaves meet wood face to face
  const touch = (a: Mass, b: Mass, n: number, m: number) =>
    a.boxes.some((x) => b.boxes.some((y) => ((n < wood.length && m < wood.length) || a.chained || b.chained ? joined(x, y) : faced(x, y))));
  const held = pieces.map((piece, n) => n < wood.length && piece.boxes[0]!.low[1] <= 0);
  for (let grew = true; grew;) {
    grew = false;
    for (const [n, piece] of pieces.entries()) {
      if (held[n] || !pieces.some((other, m) => held[m] && touch(piece, other, n, m))) continue;
      held[n] = grew = true;
    }
  }
  return masses.flatMap((_, n) => (held[wood.length + n] ? [] : [n]));
};

it('holds every leaf mass up from the ground, on every preset and at every level', () => {
  const { templates, OAKS } = libraryOf(BENCH);
  const loose: string[] = [];
  for (const [id, { built }] of templates.entries()) {
    const world = id >= OAKS;
    const { runs, boxed, rings, near, masses, carried } = rowOf(built, world);
    // Max draws every run near; Medium and Low leave the fine twigs out, but a palm's fronds. The
    // twigs' shadow casters draw the same runs, and the rings' casters the same boxes
    const carrying = runs.filter((run, n) => n < boxed || run.kind === Kind.frond);
    const palm = built.clusters.some((cluster) => cluster.kind === Kind.frond);
    const views: [string, Box[], Mass[], typeof enters][] = [
      ['near, max', runs, near, enters],
      ['near, medium', carrying, near, enters],
      // A world tree's ring carries each of its own masses, past `HELD` only as drawn; a bench
      // tree's carries its near wood through them
      ...masses.flatMap((ringMasses, ring): [string, Box[], Mass[], typeof enters][] =>
        world
          ? ring >= HELD && !palm
            ? []
            : [[`ring ${ring}`, carried[ring]!, ringMasses, enters]]
          : [
              [
                `ring ${ring}`,
                runs.slice(0, boxed).map((run) => (ring > 0 && run.radius < 8 ? celled(run) : run)),
                ring === 0 ? near : masses[1]!,
                enters,
              ],
            ],
      ),
    ];
    for (const [view, wood, viewMasses, holds] of views)
      for (const n of floating(wood, viewMasses, holds)) loose.push(`template ${id}, ${view}: mass ${n}`);
    // What the ring draws of it, its wood baked out where its leaves stand, is one piece
    if (world)
      for (const [ring, ringMasses] of masses.entries())
        for (const n of apart(rings[ring]!, ringMasses)) loose.push(`template ${id}, ring ${ring} as drawn: mass ${n}`);
  }
  expect(loose).toEqual([]);
});
