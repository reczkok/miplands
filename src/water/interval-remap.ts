import { d, std } from 'typegpu';

export const Flows = d.struct({ out: d.vec4f, kept: d.vec4f });

interface IntervalSource<Column> {
  /** Floor and depth. A negative floor marks a record outside the live slice. */
  read(column: Column, k: number): d.v2f;
  flows(column: Column, k: number): d.Infer<typeof Flows>;
}

interface IntervalTarget<Column> {
  /** Floor, ceiling and depth. */
  read(column: Column, k: number): d.v3f;
  setDepth(column: Column, k: number, water: number): void;
  setFlows(column: Column, k: number, flows: d.Infer<typeof Flows>): void;
}

/** Remaps the ground (0) and the other intervals, whose floors are listed in ascending order. */
export function remapOver<Before, After>(source: IntervalSource<Before>, target: IntervalTarget<After>) {
  const remapInto = (before: Before, oldCount: number, after: After, count: number) => {
    'use gpu';
    for (let k = d.u32(0); k <= oldCount; k++) {
      const was = source.read(before, k);
      if (was.x < 0) continue;
      let into = d.i32(-1);
      let above = d.u32(0);
      let highest = d.u32(0);
      let nextFloor = d.f32(1e9);
      let highestFloor = d.f32(-1e9);
      for (let j = d.u32(0); j <= count; j++) {
        const gap = target.read(after, j);
        if (gap.x > highestFloor) {
          highestFloor = gap.x;
          highest = j;
        }
        if (gap.x <= was.x && was.x < gap.y) {
          into = d.i32(j);
          break;
        }
        if (gap.x > was.x && gap.x < nextFloor) {
          nextFloor = gap.x;
          above = j;
        }
      }
      const kNext = std.select(std.select(highest, above, nextFloor < 1e9), d.u32(into), into >= 0);
      const gap = target.read(after, kNext);
      target.setDepth(after, kNext, gap.z + was.y);
      if (gap.x === was.x) target.setFlows(after, kNext, source.flows(before, k));
    }

    const ground = target.read(after, d.u32(0)).x;
    let carry = d.f32(0);
    let grounded = false;
    let shelf = d.u32(1);
    for (let j = d.u32(0); j <= count; j++) {
      let k = d.u32(0);
      if (!grounded && (shelf > count || target.read(after, shelf).x >= ground)) grounded = true;
      else {
        k = shelf;
        shelf++;
      }
      const gap = target.read(after, k);
      const filled = gap.z + carry;
      // A degenerate interval cannot synthesize water through negative room
      carry = std.select(std.max(filled - std.max(gap.y - gap.x, 0), 0), 0, j === count);
      target.setDepth(after, k, filled - carry);
    }
  };
  return remapInto;
}
