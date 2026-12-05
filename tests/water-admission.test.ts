import { expect, it } from 'vitest';
import { createPageLedger, RECORD_PAGES, WINDOW_PAGES } from '../src/water/pools.ts';

it('keeps charged pages unavailable until their owner gives them back', () => {
  const ledger = createPageLedger();
  const far = ledger.reserve(RECORD_PAGES - WINDOW_PAGES, 'far')!;
  expect(far).toBeDefined();
  expect(ledger.reserve(1, 'far')).toBeUndefined();
  const departure = ledger.reserve(WINDOW_PAGES, 'window')!;
  expect(departure).toBeDefined();
  departure.move('far');
  expect(ledger.assigned).toBe(RECORD_PAGES);
  expect(ledger.reserve(1, 'window')).toBeUndefined();
  departure.release();
  departure.release();
  expect(ledger.assigned).toBe(RECORD_PAGES - WINDOW_PAGES);
  expect(ledger.reserve(WINDOW_PAGES, 'window')).toBeDefined();
});
