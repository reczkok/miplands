import { d, std } from 'typegpu';

/** Depths under this hold no water or lava to draw, meet or burn. */
export const WET = 0.02;
/** Water's drift is the flux it sends over its depth, taken as at least this deep, so a film's drift stays finite. */
export const FILM = 0.25;

/**
 * How the water of two columns meets across the side between them, by the column whose top stands
 * higher:
 *
 * - `dry`: it holds no water, so none crosses.
 * - `submerged`: the lower top stands at or over its ground. The two are one body, whose surface
 *   slopes from one top to the other.
 * - `open`: the lower top stands under its ground. The water leaves its ground at the side, its
 *   surface ends flat at its top, and a sheet carries it down to the lower top.
 *
 * Every side is exactly one of the three.
 */
export const Edge = { dry: 0, submerged: 1, open: 2 } as const;

/**
 * As a lower top rises the last `HAND_OVER` cells to the higher's ground, an open side hands over
 * to a submerged one: the lower surface rises up the step and the sheet over it shortens, to the
 * whole step and no sheet as the top reaches the ground.
 */
export const HAND_OVER = 0.25;

/**
 * A side, as `edgeOf` finds it: its kind, the lip and foot of the sheet over it, one height where
 * none falls, and how far up the step, from 0 to 1, the lower surface rises towards the higher top.
 */
export const Crossing = d.struct({ kind: d.u32, lip: d.f32, foot: d.f32, joined: d.f32 });

/**
 * The side between two columns, each its ground, the stone and any lava the water stands on, and
 * its top, in either order. The sheet falls from the higher top to where the lower surface meets
 * the step, so the step's drop is split between the surface and the sheet without a jump.
 */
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

/**
 * Whether water standing on `own.x` up to `own.y` shows a side against a column beside it, its
 * ground and top: only against a dry bank, land standing at or over its ground. Against water the
 * two are one body or a sheet carries it down, and over a drop it leaves its ground at the side,
 * so no side stands there, as none stands between the window's columns.
 */
export const banksOf = (own: d.v2f, beside: d.v2f) => {
  'use gpu';
  return beside.y - beside.x <= WET && edgeOf(own, beside).kind !== Edge.open;
};

/**
 * Where water falls over an open side at a corner of four columns, each its ground and top as
 * `floors` and `levels` give them, a top past 1e8 standing for none: the lip it falls from and how
 * far that side stands open. A corner meets the water no higher than its lip as far as the side
 * stands open, so the surface comes down to the sheet. The lip is the corner's own, whichever
 * column's surface asks, so surfaces that met still meet.
 */
export const lipOf = (floors: d.v4f, levels: d.v4f) => {
  'use gpu';
  let lip = d.f32(-1e9);
  let open = d.f32(0);
  for (let n = 0; n < 4; n++) {
    if (levels[n] - floors[n] <= WET || levels[n] > 1e8) continue;
    // The columns beside it about the corner, along x and along z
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

/**
 * How high the surface over water standing on `own.x` up to `own.y` rises at a corner towards the
 * water of a column about it, its ground and top, and how much of that water it joins: wholly to a
 * top no higher than its own, and towards a higher one as the side between them is.
 */
export const riseOf = (column: d.v2f, own: d.v2f) => {
  'use gpu';
  if (column.y <= own.y) return d.vec2f(column.y, 1);
  const edge = edgeOf(column, own);
  return d.vec2f(edge.foot, edge.joined);
};

/**
 * Water whitens with air by the power it spends: its flux, in cells² a second, times the height it
 * loses, a surface's to friction over a cell or a sheet's drop, from clear at `AERATES[0]` to white
 * at `AERATES[1]`. Far water carries no flux, so it stays clear: a known limit.
 */
export const AERATES = [2, 24] as const;

/** How white water is with air, from 0 to 1, as `AERATES` says. */
export const aerationOf = (flux: number, drop: number) => {
  'use gpu';
  return std.smoothstep(AERATES[0], AERATES[1], flux * drop);
};
