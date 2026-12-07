import { d, std } from 'typegpu';

/** Minimum depth shared by surface drawing and contact queries */
export const WET = 0.02;
/** Clamp depth when converting flux to velocity so thin films stay finite */
export const FILM = 0.25;

/**
 * When the higher surface is dry there is no crossing. Otherwise the two surfaces join if the
 * lower one reaches the upper bed. An exposed step carries a falling sheet
 */
export const Edge = { dry: 0, submerged: 1, open: 2 } as const;

/** Raise the lower surface through the final fraction of a cell so the sheet disappears continuously */
export const HAND_OVER = 0.25;

const Crossing = d.struct({ kind: d.u32, lip: d.f32, foot: d.f32, joined: d.f32 });

/** Inputs are (bed, surface) in either order. The sheet covers the drop left above the joined surface */
export const edgeOf = (a: d.v2f, b: d.v2f) => {
  'use gpu';
  const high = std.select(b, a, a.y >= b.y);
  const low = std.select(a, b, a.y >= b.y);
  if (high.y - high.x <= WET) return Crossing({ kind: Edge.dry, lip: high.y, foot: high.y, joined: 0 });
  const under = high.x - low.y;
  if (under <= 0) return Crossing({ kind: Edge.submerged, lip: high.y, foot: high.y, joined: 1 });
  const joined = 1 - std.smoothstep(0, HAND_OVER, under);
  return Crossing({ kind: Edge.open, lip: high.y, foot: std.mix(low.y, high.y, joined), joined });
};

/** Draw vertical sides against dry banks. An exposed drop has its own falling sheet */
export const banksOf = (own: d.v2f, beside: d.v2f) => {
  'use gpu';
  return beside.y - beside.x <= WET && edgeOf(own, beside).kind !== Edge.open;
};

/**
 * All four columns use the same lip height so joined surfaces meet at the corner.
 * A level above 1e8 marks a missing column
 */
export const lipOf = (floors: d.v4f, levels: d.v4f) => {
  'use gpu';
  let lip = d.f32(-1e9);
  let open = d.f32(0);
  for (let n = 0; n < 4; n++) {
    if (levels[n] - floors[n] <= WET || levels[n] > 1e8) continue;
    // XOR with 1 or 2 steps across x or z
    for (let k = 1; k < 3; k++) {
      const m = n ^ k;
      if (levels[m] >= levels[n]) continue;
      const edge = edgeOf(d.vec2f(floors[n], levels[n]), d.vec2f(floors[m], levels[m]));
      if (edge.kind !== Edge.open) continue;
      lip = std.max(lip, levels[n]);
      open = std.max(open, 1 - edge.joined);
    }
  }
  return d.vec2f(lip, open);
};

/** Return the height and joining weight contributed by a neighbouring column */
export const riseOf = (column: d.v2f, own: d.v2f) => {
  'use gpu';
  if (column.y <= own.y) return d.vec2f(column.y, 1);
  const edge = edgeOf(column, own);
  return d.vec2f(edge.foot, edge.joined);
};

/** Aeration follows power dissipated per face, proportional to flux times the lost head */
export const AERATES = [2, 24] as const;

export const aerationOf = (flux: number, drop: number) => {
  'use gpu';
  return std.smoothstep(AERATES[0], AERATES[1], flux * drop);
};
