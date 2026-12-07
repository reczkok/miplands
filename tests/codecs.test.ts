import { describe, expect, it } from 'vitest';
import { answerOf, LEAVE, Mode, ruleOf, tellsTrees } from '../src/world/bricks.ts';
import {
  barky,
  floored,
  GROVE_LEAVES,
  Kind,
  kindInWord,
  layered,
  leafKindOf,
  leafPlaceOf,
  leafy,
  rocky,
  turfy,
  welling,
  withKindInWord,
  woody,
} from '../src/world/cells.ts';
import { faceKindOf, kindShade } from '../src/render/faces.ts';
import { crownOf, treeTemplateOf, treeTurnOf, treeWordOf } from '../src/world/recipes.ts';

const KINDS = Object.values(Kind);
/** A fixed run of words to fill the other fields with. */
const words = Array.from({ length: 64 }, (_, n) => Math.imul(n + 1, 0x9e3779b9) >>> 0);

describe('the kind traits', () => {
  // The classes as the kinds' numbers gave them before the trait table
  const by = {
    woody: (k: number) =>
      k === Kind.wood ||
      k === Kind.leaf ||
      (k >= Kind.fir && k <= Kind.bark) ||
      (k >= Kind.oakBark && k <= Kind.palmBark) ||
      k === Kind.frond,
    barky: (k: number) => k >= Kind.oakBark && k <= Kind.palmBark,
    leafy: (k: number) => k === Kind.leaf || (k >= Kind.fir && k <= Kind.rust) || k === Kind.frond,
    turfy: (k: number) => k === Kind.grass || (k >= Kind.podzol && k <= Kind.coarse),
    floored: (k: number) => k >= Kind.podzol && k <= Kind.gravel,
    welling: (k: number) => k === Kind.spring || k === Kind.drain,
    // Faces read these two, and no face is air's
    layered: (k: number) => k !== Kind.air && (k < Kind.lamp || k === Kind.snow || (k >= Kind.podzol && k <= Kind.gravel)),
    rocky: (k: number) => k === Kind.ash || k === Kind.clay || k === Kind.basalt,
  };
  const now = { woody, barky, leafy, turfy, floored, welling, layered, rocky };

  it.each(Object.keys(by) as (keyof typeof by)[])('gives %s the kinds the ranges did', (trait) => {
    expect(KINDS.filter(now[trait])).toEqual(KINDS.filter(by[trait]));
    // No kind outside the table, up to the 5 bits' last, joins a class
    for (let k = KINDS.length; k < 32; k++) expect(now[trait](k)).toBe(false);
  });

  it("places a grove tree's leaves as the fir arithmetic did, and back", () => {
    for (const kind of GROVE_LEAVES) {
      const place = kind === Kind.leaf ? 0 : kind - Kind.fir + 1;
      expect([leafPlaceOf(kind), leafKindOf(place)]).toEqual([place, kind]);
    }
  });
});

describe('the codecs', () => {
  it('round-trips a cell of a volume word, leaving the other three', () => {
    for (const word of words) {
      for (let at = 0; at < 4; at++) {
        for (const kind of KINDS) {
          const made = withKindInWord(word, at, kind) >>> 0;
          expect(kindInWord(made, at)).toBe(kind);
          for (let other = 0; other < 4; other++) if (other !== at) expect(kindInWord(made, other)).toBe(kindInWord(word, other));
        }
      }
    }
  });

  it("round-trips a face's kind through its shade", () => {
    const others = 0xffffffff & ~kindShade(0x1f);
    for (const word of words) for (const kind of KINDS) expect(faceKindOf((word & others) | kindShade(kind))).toBe(kind);
  });

  it("round-trips a tree's word", () => {
    for (const [n, word] of words.entries()) {
      const [template, turn, leaves] = [word & 0xff, n & 7, KINDS[n % KINDS.length]!];
      const packed = treeWordOf(template, turn, leaves);
      expect([treeTemplateOf(packed), treeTurnOf(packed), crownOf(packed)]).toEqual([template, turn, leaves]);
    }
  });

  it("reads a rule's answers by the kind it meets", () => {
    for (const kind of KINDS) {
      for (const mode of Object.values(Mode)) {
        const rule = ruleOf(kind, mode);
        const answers = [answerOf(rule, Kind.air), answerOf(rule, Kind.wood), answerOf(rule, Kind.stone)];
        expect(answers).toEqual(mode === Mode.coat ? [LEAVE, LEAVE, kind] : mode === Mode.fill ? [kind, LEAVE, LEAVE] : [kind, kind, kind]);
        expect(tellsTrees(rule)).toBe(answers[0] !== answers[1]);
      }
    }
  });
});
