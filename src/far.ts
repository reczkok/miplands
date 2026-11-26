/**
 * The far land's dev settings, read once as the page loads from the address, or from the
 * environment (`SMOOTH`, `FAR`) for the tests and shots. The shaders compile them in, so a new
 * value takes the next load.
 * - `?smooth=<cells>`: the far maps keep their own blocks out to the first map that begins at or
 *   past this many cells and smooth from there, 6000 when it is left out. `smooth=0` smooths from
 *   the width-16 map out, as the far land did before it kept its blocks.
 * - `?far=ledges`: a block's bare rock walls from the width-8 map out shade as the one-block
 *   ledges they stand for.
 */
const env = (globalThis as { process?: { env: Record<string, string | undefined> } }).process?.env;
const params = typeof location === 'undefined' ? undefined : new URLSearchParams(location.search);
const asked = (params ? params.get('far') : env?.FAR)?.split(/[ ,+]/) ?? [];
const smooth = params ? params.get('smooth') : env?.SMOOTH;

/** Whether the page loaded with the rock walls shading as ledges. */
export const ledges = asked.includes('ledges');

/** How far out, in cells, the far land turns from its maps' blocks to one smooth surface. */
export const smoothFrom = smooth ? Number(smooth) : 6000;
