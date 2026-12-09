import { expect, it } from 'vitest';
import { BENCH, FULL } from '../src/world/recipes.ts';
import { rowsNow } from '../src/world/recipes/library.ts';

it('keeps thin wood faces off cell planes and off each other', () => {
  const { templateRows, runRows } = rowsNow(BENCH);
  const near = (a: number, b: number) => Math.abs(a - b) < 0.002;
  const conflicts: string[] = [];
  for (const [id, template] of templateRows.entries()) {
    const thin = runRows.slice(template.runs.x, template.runs.x + template.runs.y).filter((run) => run.radius < FULL);
    for (const [n, run] of thin.entries()) {
      for (let k = 0; k < 3; k++) {
        expect(run.high[k]! - run.low[k]!).toBeGreaterThanOrEqual(0.05);
        for (const face of [run.low[k]!, run.high[k]!])
          if (near(face, Math.round(face))) conflicts.push(`${id}: run ${n} on plane ${face}`);
        for (const other of thin.slice(0, n)) {
          const across = [0, 1, 2].every(
            (m) => m === k || Math.min(run.high[m]!, other.high[m]!) - Math.max(run.low[m]!, other.low[m]!) > 0,
          );
          if (!across) continue;
          if (near(run.low[k]!, other.low[k]!) || near(run.high[k]!, other.high[k]!))
            conflicts.push(`${id}: run ${n} shares a face on ${k}`);
        }
      }
    }
  }
  expect(conflicts).toEqual([]);
});
