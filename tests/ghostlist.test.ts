import { expect, it } from 'vitest';

/**
 * The face pass's room in the ghost's list, modelled on the CPU: each workgroup a step machine
 * over one shared count, each step one atomic operation, run in every interleaving of three
 * workgroups. A workgroup either lists its faces at the start it took or is walked; the list must
 * hold exactly the faces listed, `[0, count)` split into the listed workgroups' rooms.
 */

/** One atomic operation on the count: what it does, and where the workgroup goes next with its answer. */
type Step = (count: number) => { count: number; next: Machine };
/** A workgroup's state: its next atomic step, or done with the start it listed at, -1 where walked. */
type Machine = { step: Step } | { start: number };

const FACES = 10;

/** The pass at 613e287: add its faces, and where they pass the list's end, subtract them again. */
function addThenSub(many: number): Machine {
  return {
    step: (count) => {
      const start = count;
      if (start + many <= FACES) return { count: count + many, next: { start } };
      return { count: count + many, next: { step: (now) => ({ count: now - many, next: { start: -1 } }) } };
    },
  };
}

/**
 * The pass now: load the count, then take room by compare-exchange only where the faces fit. A
 * weak exchange may fail with the count unchanged, which `spurious` explores once a workgroup.
 */
function compareExchange(many: number): Machine {
  const loop = (start: number, spurious: boolean): Machine => {
    if (start + many > FACES) return { start: -1 };
    return {
      step: (count) => {
        if (count !== start) return { count, next: loop(count, spurious) };
        return { count: count + many, next: { start } };
      },
      ...(spurious && { failed: () => loop(start, false) }),
    } as Machine;
  };
  return { step: (count) => ({ count, next: loop(count, true) }) };
}

/** Every final state of the workgroups run from `machines` in every interleaving, the list holding `ahead` faces before them: the count and each one's start. */
function outcomes(machines: readonly Machine[], ahead: number) {
  const ends: { count: number; starts: number[] }[] = [];
  const run = (count: number, now: readonly Machine[]) => {
    const live = now.flatMap((machine, n) => ('step' in machine ? [n] : []));
    if (live.length === 0) {
      ends.push({ count, starts: now.map((machine) => (machine as { start: number }).start) });
      return;
    }
    for (const n of live) {
      const machine = now[n] as { step: Step; failed?: () => Machine };
      const { count: after, next } = machine.step(count);
      run(after, now.map((each, at) => (at === n ? next : each)));
      if (machine.failed) run(count, now.map((each, at) => (at === n ? machine.failed!() : each)));
    }
  };
  run(ahead, machines);
  return ends;
}

/** What is wrong with a final state: the count not the faces listed, or rooms that overlap or leave a gap. */
function wrong({ count, starts }: { count: number; starts: number[] }, sizes: readonly number[], ahead: number) {
  const listed = [[0, ahead] as const, ...sizes.map((many, n) => [starts[n]!, many] as const).filter(([start]) => start >= 0)];
  const cells = new Array<number>(Math.max(count, FACES)).fill(0);
  for (const [start, many] of listed) for (let at = start; at < start + many; at++) cells[at]!++;
  if (cells.some((times, at) => (at < count ? times !== 1 : times !== 0))) return `count ${count}, rooms ${JSON.stringify(listed)}`;
  return undefined;
}

/** The workgroups' sizes about the list's end, a start already in it before them. */
const CASES = [[0, 6, 6, 3], [4, 4, 5, 2], [4, 7, 2, 3], [5, 6, 1, 4], [3, 8, 2, 2], [7, 3, 4, 1], [0, 5, 5, 5], [8, 1, 2, 3]] as const;

/** Each case's wrong final states under `scheme`, the list holding `ahead` faces before the three. */
function failures(scheme: (many: number) => Machine) {
  return CASES.flatMap(([ahead, ...sizes]) => outcomes(sizes.map(scheme), ahead).flatMap((end) => wrong(end, sizes, ahead) ?? []));
}

it('lists faces only where they fit, whatever order three workgroups take room in', () => {
  // The interleaving the verifier named: A adds past the end, B too, A gives back, C fits, B gives back
  expect(failures(addThenSub).length).toBeGreaterThan(0);
  expect(failures(compareExchange)).toEqual([]);
});

it('walks a workgroup only where its faces did not fit when it looked', () => {
  // A workgroup walked though the list had room for it at the end would be a needless walk, never a lost face
  for (const [ahead, ...sizes] of CASES) {
    for (const { count, starts } of outcomes(sizes.map(compareExchange), ahead)) {
      for (const [n, start] of starts.entries()) if (start < 0) expect(count + sizes[n]!).toBeGreaterThan(FACES);
    }
  }
});
