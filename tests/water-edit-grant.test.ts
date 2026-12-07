import { recordingRoot } from '@typegpu/kit/testing';
import { expect, it } from 'vitest';
import { create as makeBricks, Mode, ruleOf, SIDE, tileKey } from '../src/world/bricks.ts';
import { Kind } from '../src/world/cells.ts';
import { create, POOLS } from '../src/water/pools.ts';

it('charges a whole draft at once and cancels before any publication', async () => {
  const { root } = recordingRoot();
  const water = create(root);
  try {
    const draft = makeBricks();
    const sheet = Uint16Array.from({ length: SIDE * SIDE }, (_, index) => index);
    draft.lay(2, 8, 3, sheet, sheet.length, ruleOf(Kind.stone, Mode.all));
    const replacement = draft.brick(2, 8, 3)!;
    const pending = water.reserveEdit({ revision: 1, bricks: [[2, 8, 3, replacement]], openings: [] });
    expect(water.pageLedger.assigned).toBe(1);
    expect(water.leases.free).toBe(POOLS - 1);
    const answer = await pending;
    expect(answer.kind).toBe('granted');
    if (answer.kind !== 'granted') throw new Error('one sheet fits in an empty store');
    expect(answer.pages).toBe(1);
    answer.cancel();
    expect(water.pageLedger.assigned).toBe(0);
    expect(water.leases.free).toBe(POOLS);

    const full = water.pageLedger.reserve(water.pageLedger.room('window'), 'window')!;
    expect(await water.reserveEdit({ revision: 1, bricks: [[2, 8, 3, replacement]], openings: [] })).toEqual({
      kind: 'waiting',
      reason: 'records-room',
    });
    expect(water.leases.at(tileKey(2, 3))).toBeUndefined();
    expect(water.leases.free).toBe(POOLS);
    full.release();

    const next = await water.reserveEdit({ revision: 1, bricks: [[2, 8, 3, replacement]], openings: [] });
    expect(next.kind).toBe('granted');
    if (next.kind === 'granted') next.commit();
    expect(water.leases.at(tileKey(2, 3))?.filled).toBe(false);
    expect(water.leases.free).toBe(POOLS - 1);
    const newSession = recordingRoot();
    const rebuilt = create(newSession.root);
    try {
      expect(rebuilt.pageLedger.assigned).toBe(0);
      expect(rebuilt.bedReceipts.pending).toBe(0);
      expect(rebuilt.leases.free).toBe(POOLS);
    } finally {
      rebuilt.destroy();
      newSession.root.destroy();
    }
  } finally {
    water.destroy();
    root.destroy();
  }
});
