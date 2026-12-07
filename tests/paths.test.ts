import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { SCRIPTS, trace } from './paths.ts';

/**
 * Golden traces: each frame's feet along the scripts in paths.ts, as the player moved them before
 * the mode machine. `RECORD=1` writes them again. None of the scripts touches a row whose
 * behaviour the machine changes: no roof on wings, no thermal, no water on wings, nothing faster
 * than a cell's slab, no shove.
 */
const FIXTURE = new URL('./fixtures/paths.json', import.meta.url);
const TOLERANCE = 1e-3;
const recording = process.env.RECORD === '1';
const golden: Record<string, number[]> = !recording && existsSync(FIXTURE) ? JSON.parse(readFileSync(FIXTURE, 'utf8')) : {};

describe('golden traces', () => {
  it.skipIf(!recording)('records', () => {
    const traces = Object.fromEntries(
      Object.entries(SCRIPTS).map(([name, script]) => [name, trace(script).map((v) => Math.round(v * 1e6) / 1e6)]),
    );
    writeFileSync(FIXTURE, `${JSON.stringify(traces)}\n`);
  });

  it.skipIf(recording).each(Object.keys(SCRIPTS))('%s follows its golden path within 1e-3 cell', (name) => {
    const want = golden[name]!;
    const got = trace(SCRIPTS[name]!);
    expect(got.length).toBe(want.length);
    let worst = 0;
    let at = 0;
    for (let n = 0; n < got.length; n++) {
      const off = Math.abs(got[n]! - want[n]!);
      if (off > worst) [worst, at] = [off, n];
    }
    expect(worst, `${name}: frame ${Math.floor(at / 3)}, axis ${at % 3}`).toBeLessThan(TOLERANCE);
  });
});
