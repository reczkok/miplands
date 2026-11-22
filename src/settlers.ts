import { instances, meshPool } from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import type { TgpuRoot } from 'typegpu';
import { quat, vec3 } from 'wgpu-matrix';
import type { Shape } from './blocks.ts';
import { styleAt, type Land } from './buildings.ts';
import { Mode } from './bricks.ts';
import { Kind } from './cells.ts';
import { shapeOver, type Edge, type Row } from './edges.ts';
import * as foundingOf from './founding.ts';
import { columnKey, dwelt, type Style } from './houses.ts';
import { facing, type Player } from './player.ts';
import type * as townOf from './town.ts';
import type { Carry } from './walkers.ts';

/**
 * Toy 6, behind `?found`: a full town offers to found another. It stands its painted gable on
 * trestles beside its square, the only sign, and it waits. The player lifts it as they lift a
 * star's core and carries it in flight; set down on open ground the dawn light reaches, far out over
 * the country, it stakes a hearthstone, and a party leaves in file with the gable and a cart of
 * timber, on the town's own walk. At the hearthstone they found a second town, the same town code
 * again: the gable stands first, the first house rises round it, and the town grows from its own
 * land. Set down anywhere else it stays carried, and one line says why. The pieces are
 * `founding.ts`'s forms.
 */

type V3 = [number, number, number];
type Town = ReturnType<typeof townOf.create>;

/** A town offers once it has this many houses lived in, or has filled its footprint, with this many logs to spare. */
const OFFER = { houses: 12, logs: 8 };
/** How far a new hearth must stand from any town's: out past its land and over the country, as far as the light reaches. */
const APART = 300;
/** How far a hearth and its first house keep from a relay or a monument, so the light's pillar stands off the square. */
const ROOM = 12;
/** How far past the hearthstone the first house stands, from the way the party came. */
const FIRST = 9;
/** How far the gable leans back across its carrier's shoulders, its painted face up towards those behind. */
const LEAN = 0.8;
/** The steepest a hearth's ground may run across its square, and how clear of trees it must be. */
const STEEP = 3;
const CLEAR = 3;
/** How far ahead of the eye and below it the gable is held, how far ahead it is set down, and how far the player reaches to lift it. */
const HELD = { out: 11, below: 3.2 };
const SET = 4;
const LIFTS = 8;
/** What the party carries: the gable, the cart of timber, then logs and a basket. */
const PARTY: readonly Carry[] = ['beam', 'barrow', 'log', 'log', 'basket'];
/** How high over its carrier's feet the gable's foot rides. */
const SHOULDER = 1.9;

export interface Needs {
  player: Player;
  /** The land as the town's buildings read it, and whether water stands over a column. */
  land: Land;
  wet: (x: number, z: number) => boolean;
  /** Puts shapes into the cells. */
  stamp: (shapes: readonly Shape[]) => void;
  /** Dresses the founding's pieces: those by the first town, and those of the new one once it is laid. */
  dress: (mother: readonly Edge[], daughter: readonly Edge[]) => void;
  /** Whether the dawn light reaches a column, and the light's glimmer over ground a hearth may take, shown while the gable is carried. */
  reaches: (x: number, z: number) => boolean;
  /** Where the relays and monuments stand. */
  lights: () => readonly (readonly number[])[];
  glimmer: (shown: boolean) => void;
  /** Registers the new town's hearthstone with the light, whose dawns light it. */
  hearth: (at: readonly number[], reached: (first: boolean) => void) => { lit: boolean } | undefined;
  tell: (words: string) => void;
  /** The town that offers, and the one it founds, made and waiting for its hearth. */
  mother: Town;
  daughter: Town;
}

/** Where the offer stands: waiting on its trestles, carried, staked with the party walking, or founded. */
export type Stage = 'none' | 'offered' | 'carried' | 'walking' | 'founded';

/** Turns a box about the vertical, then about its own back, as the dressing turns its rows. */
function turned(yaw: number, tilt = 0, out = quat.create()) {
  quat.fromAxisAngle([0, 1, 0], yaw, out);
  if (tilt) quat.multiply(out, quat.fromAxisAngle([0, 0, 1], tilt), out);
  return out;
}

export function create(root: TgpuRoot, needs: Needs) {
  const { player, land } = needs;
  const pool = meshPool.create(root, meshPool.roomFor([meshes.box()]));
  const box = pool.add(meshes.box());
  /** The panel's boxes while it is off its cells: carried, or on its carrier's shoulders. */
  const set = instances.create(root, pool, { capacity: 1024 });
  let draws: { id: instances.Id; row: Row }[] = [];
  const spin = quat.create();
  const pose = quat.create();
  const offset = vec3.create();
  let state = 0x9e3779b1;
  const random = () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };

  let stage: Stage = 'none';
  /** The first town's style, which the gable, the hearthstone's pennant and the first house carry. */
  let style: Style | undefined;
  /** The gable as it stands on its trestles, the hearthstone, and the first house round the gable. */
  let gable: foundingOf.Form | undefined;
  let stone: foundingOf.Form | undefined;
  let first: foundingOf.Form | undefined;
  /** The new town's own style, read off its land before the hearthstone's flags go down. */
  let own: Style | undefined;
  let hearth: V3 | undefined;
  let party: number[] = [];
  let raised = false;
  let checkIn = 0;
  let said = '';
  let glimmering = false;
  /** The light's hold on the new hearth, and the dawns that have reached it. */
  let lit: { lit: boolean } | undefined;
  let dawns = 0;

  const panel = () => gable!.panel!;
  /** The panel's cells in a frame. */
  const cellsOf = (frame: foundingOf.Frame) => {
    const cells: V3[] = [];
    panel().tops.forEach((top, u) => {
      for (let y = 0; y < top; y++) {
        const [at] = foundingOf.placed([{ at: [u + 0.5, y + 0.5, 0.5], size: [1, 1, 1], yaw: 0, color: [0, 0, 0], roughness: 1 }], frame);
        cells.push(at!.at.map(Math.floor) as V3);
      }
    });
    return cells;
  };
  /** The trestles' rows alone, the gable lifted off them. */
  const trestles = (): foundingOf.Form => {
    const { face, back, trim } = panel();
    return { ...gable!, rows: gable!.rows.slice(face.length + back.length + trim.length) };
  };
  /** Dresses what stands of the founding, by the first town and by the new one. */
  const dress = (onStand: foundingOf.Form | undefined) => {
    const laid = needs.daughter.laid !== undefined;
    const here = [...(onStand ? [onStand] : []), ...(stone && !laid ? [stone] : [])];
    const there = laid ? [...(stone ? [stone] : []), ...(first ? [first] : [])] : [];
    needs.dress(here, there);
  };

  /**
   * Shows the panel's boxes with its middle at a point, its face turned to `yaw`'s way as `placed`
   * turns it and its top leant back `lean` from its face; or hides them.
   */
  function show(at?: { middle: readonly number[]; yaw: number; lean?: number }) {
    if (!at) {
      for (const { id } of draws) set.remove(id);
      draws = [];
      return;
    }
    const { body, face, back, trim, width, tops } = panel();
    const rows = [...body, ...face, ...back, ...trim];
    const height = Math.max(...tops);
    turned(at.yaw, 0, pose);
    if (at.lean) quat.multiply(pose, quat.fromAxisAngle([1, 0, 0], -at.lean), pose);
    if (!draws.length) draws = rows.map((row) => ({ id: set.add(box, { scale: row.size, color: row.color, roughness: row.roughness }), row }));
    rows.forEach((row, n) => {
      vec3.transformQuat([row.at[0] - width / 2, row.at[1] - height / 2, row.at[2] - 0.5], pose, offset);
      quat.multiply(pose, turned(row.yaw, row.tilt, spin), spin);
      set.write(draws[n]!.id, { position: [at.middle[0]! + offset[0]!, at.middle[1]! + offset[1]!, at.middle[2]! + offset[2]!], rotation: [...spin] });
    });
  }

  /** Levels the hearthstone's ground into the slope: its square cut or filled to the middle's ground, the cells round it eased to it a cell a ring. */
  function sink(x: number, z: number): { shapes: Shape[]; land: Land } {
    const g = land.ground(x, z);
    const graded = new Map<number, number>();
    const [air, fill]: V3[][] = [[], []];
    const tops = new Map<number, V3[]>();
    for (let dz = -3; dz <= 3; dz++) {
      for (let dx = -3; dx <= 3; dx++) {
        const [cx, cz] = [x + dx, z + dz];
        const r = Math.max(Math.abs(dx), Math.abs(dz)) - 1;
        const here = land.ground(cx, cz);
        const to = Math.min(Math.max(here, g - Math.max(0, r)), g + Math.max(0, r));
        if (to === here) continue;
        graded.set(columnKey(cx, cz), to);
        for (let y = to; y < here; y++) air.push([cx, y, cz]);
        for (let y = here; y < to - 1; y++) fill.push([cx, y, cz]);
        const kind = land.surface(cx, cz) ?? Kind.grass;
        if (!tops.has(kind)) tops.set(kind, []);
        tops.get(kind)!.push([cx, to - 1, cz]);
      }
    }
    const shapes = [...(air.length ? [shapeOver(air, Kind.air, Mode.all)] : []), ...(fill.length ? [shapeOver(fill, Kind.soil, Mode.all)] : []), ...[...tops].map(([kind, cells]) => shapeOver(cells, kind, Mode.all))];
    return { shapes, land: { ...land, ground: (cx, cz) => graded.get(columnKey(cx, cz)) ?? land.ground(cx, cz) } };
  }

  /** Why the ground at a column takes no hearth: not lit by the dawn, too near a town, or not open; undefined where it does. */
  function refusal(x: number, z: number): string | undefined {
    if (!needs.reaches(x, z)) return 'The gable wants ground the dawn light reaches';
    for (const town of [needs.mother, needs.daughter]) {
      const home = town.laid?.hearth;
      if (home && Math.hypot(home[0] - x, home[2] - z) < APART) return 'Too near a town: a new hearth needs country of its own';
    }
    let low = Infinity;
    let high = -Infinity;
    for (let dz = -CLEAR; dz <= CLEAR; dz++) {
      for (let dx = -CLEAR; dx <= CLEAR; dx++) {
        if (needs.wet(x + dx, z + dz)) return 'Not in the water: a hearth wants dry ground';
        if (land.tree(x + dx, z + dz)) return 'Trees stand here: a hearth wants open ground';
        const ground = land.ground(x + dx, z + dz);
        [low, high] = [Math.min(low, ground), Math.max(high, ground)];
      }
    }
    if (high - low > STEEP) return 'Too steep for a hearth';
    // The first house stands past the hearthstone from the first town; both keep off the lights
    const home = needs.mother.laid?.hearth;
    const away = home ? Math.hypot(x - home[0], z - home[2]) || 1 : 1;
    const house = home ? [x + ((x - home[0]) / away) * FIRST, z + ((z - home[2]) / away) * FIRST] : [x, z];
    for (const at of needs.lights()) if (Math.hypot(at[0]! - x, at[2]! - z) < ROOM || Math.hypot(at[0]! - house[0]!, at[2]! - house[1]!) < ROOM) return 'Too near a light: a hearth wants its square clear of relays';
    return undefined;
  }

  /** The ground the gable would be set down on: a few cells ahead of the player. */
  function ahead(): [number, number] {
    const look = facing(player.yaw, 0);
    return [Math.floor(player.position[0]! + look[0] * SET), Math.floor(player.position[2]! + look[2] * SET)];
  }

  /** Stands the gable on its trestles beside the square: off the hearth away from its stores, clear of the houses. */
  function offer() {
    const laid = needs.mother.laid;
    if (!laid) return false;
    const [hx, , hz] = laid.hearth;
    const logs = laid.spots.logs.at;
    const away = Math.atan2(logs[2] - hz, logs[0] - hx);
    style = laid.style;
    const taken = (x: number, z: number) => laid.houses.some((house) => [-4, 0, 4].some((dx) => [-2, 0, 2].some((dz) => house.columns.has(columnKey(x + dx, z + dz)))));
    for (const out of [10, 12, 14]) {
      for (const turn of [-2.3, Math.PI, 2.9, -0.6, 0.6, 1.7, -1.7]) {
        const [x, z] = [Math.floor(hx + Math.cos(away + turn) * out), Math.floor(hz + Math.sin(away + turn) * out)];
        if (taken(x, z) || needs.wet(x, z)) continue;
        gable = foundingOf.plan('gable', { land, x: x + 0.5, z: z + 0.5, toward: [hx, hz], style }, random);
        needs.stamp(gable.shapes);
        dress(gable);
        stage = 'offered';
        return true;
      }
    }
    return false;
  }

  function stake(x: number, z: number) {
    const way = needs.mother.wayTo([x + 0.5, z + 0.5]);
    if (!way?.reached) {
      // No walk there: the gable goes back on its trestles
      needs.tell('No walk reaches there from the town: the gable goes back to its trestles');
      show(undefined);
      needs.stamp(gable!.shapes);
      dress(gable);
      stage = 'offered';
      return;
    }
    const [hx, , hz] = needs.mother.laid!.hearth;
    own = styleAt(land, x, z);
    // Sunk into the slope, not raised on it
    const sunk = sink(x, z);
    stone = foundingOf.plan('hearthstone', { land: sunk.land, x: x + 0.5, z: z + 0.5, toward: [hx, hz], style }, random);
    needs.stamp([...sunk.shapes, ...stone.shapes]);
    hearth = stone.marks.hearth!;
    dress(trestles());
    party = needs.mother.depart(way.line, PARTY);
    stage = 'walking';
    needs.tell(`A party of ${party.length} sets out from the town`);
  }

  return {
    renderer: set.renderer(),

    /** Lifts the gable within reach, or sets the carried one down; says whether it did either, so C goes on to a star's core when not. */
    haul() {
      if (stage === 'carried') {
        const [x, z] = ahead();
        const [px, py, pz] = player.position;
        const why = py! - land.ground(Math.floor(px!), Math.floor(pz!)) > 6 ? 'Come down to set the gable on the ground' : refusal(x, z);
        if (why) {
          needs.tell(why);
          return true;
        }
        stake(x, z);
        return true;
      }
      if (stage !== 'offered' || !gable) return false;
      const lift = gable.marks.lift!;
      const [px, py, pz] = player.position;
      if (Math.hypot(lift[0] - px!, lift[1] - py!, lift[2] - pz!) > LIFTS) return false;
      // Off its trestles: its cells taken out, its boxes carried
      needs.stamp([shapeOver(cellsOf(gable.frame!), Kind.air, Mode.all)]);
      dress(trestles());
      stage = 'carried';
      return true;
    },

    /** Whether the player holds the gable. */
    get carrying() {
      return stage === 'carried';
    },

    /** Watches the town for its offer, carries the gable, walks the party and founds the town. */
    update(dt: number, eye: readonly number[]) {
      const { mother, daughter } = needs;
      if (stage === 'none' && (checkIn -= dt) <= 0) {
        checkIn = 1;
        const laid = mother.laid;
        const homes = laid?.houses.filter((house) => dwelt(house.plot.use ?? 'cottage')).length ?? 0;
        if (laid && (homes >= OFFER.houses || laid.full) && (laid.stores?.logs ?? 0) >= OFFER.logs) offer();
      }
      if (stage === 'walking' && mother.arrived(party)) {
        mother.part(party);
        stage = 'founded';
        lit = needs.hearth(stone!.marks.fire!, () => dawns++);
      }
      // Once the new town is laid, the gable stands where the first house's front will be and the house rises round it
      if (stage === 'founded' && daughter.laid && !raised) {
        const [hx, , hz] = mother.laid!.hearth;
        first = foundingOf.plan('first', { land, x: hearth![0], z: hearth![2], toward: [hx, hz], style, panel: panel() }, random);
        // The town's square is laid over the hearthstone's ground: its flags go back down on it
        needs.stamp([...stone!.shapes, first.shapes.at(-1)!]);
        raised = daughter.raiseFirst(first.plot!);
        show(undefined);
        dress(undefined);
      }
      // Its walls done, the house's cells are laid round the gable again
      if (raised && first && !daughter.laid?.site && first.frame) {
        needs.stamp([first.shapes.at(-1)!]);
        first.frame = undefined;
      }
      if ((stage === 'carried') !== glimmering) needs.glimmer((glimmering = stage === 'carried'));
      if (stage === 'carried') {
        // Held ahead and low in the view, its face to the player
        const held = facing(player.yaw, player.pitch);
        const [x, z] = [eye[0]! + held[0] * HELD.out, eye[2]! + held[2] * HELD.out];
        // Never into the ground: looking down at a site, it stands on the ground there instead
        const lowest = land.ground(Math.floor(x), Math.floor(z)) + Math.max(...panel().tops) / 2 + 0.2;
        show({ middle: [x, Math.max(lowest, eye[1]! + held[1] * HELD.out - HELD.below), z], yaw: player.yaw + Math.PI });
      } else if (stage === 'walking') {
        // Broadside across its carrier's shoulders, its foot behind them and its painted face leant back to those following
        const figure = mother.figures[party[0]!];
        const half = Math.max(...panel().tops) / 2;
        const [bx, bz] = [-Math.sin(figure?.heading ?? 0), -Math.cos(figure?.heading ?? 0)];
        const back = Math.sin(LEAN) * half;
        if (figure) show({ middle: [figure.x + bx * back, figure.y + SHOULDER + Math.cos(LEAN) * half, figure.z + bz * back], yaw: figure.heading, lean: LEAN });
      }
      said = stage === 'carried' ? (refusal(...ahead()) ?? '') : '';
      set.flush();
    },

    /** Where the new town's hearth goes, once its party has arrived. */
    get site() {
      return stage === 'founded' && hearth ? { x: Math.floor(hearth[0]), z: Math.floor(hearth[2]) } : undefined;
    },

    /** The new town's own style, read off its land at the hearthstone. */
    get style() {
      return own;
    },

    /** The one line the carried gable needs now: why the ground ahead takes no hearth, or nothing. */
    get prompt() {
      return stage === 'carried' ? said || 'C sets the gable down here' : '';
    },

    /** Why the ground at a column takes no hearth, or undefined where it does, for shots that look for one. */
    why: refusal,

    /** The offer as it stands, for shots and tests. */
    get laid() {
      return { stage, stand: gable && { at: gable.marks.lift!, apex: gable.marks.apex! }, hearth, party: [...party], lit: lit?.lit ?? false, dawns, style, own, first: first?.plot && { door: first.marks.door, apex: first.marks.apex } };
    },

    /** Offers at once, as a shot does rather than waiting for the town to grow to it. */
    offer: () => stage === 'none' && offer(),

    destroy() {
      set.destroy();
      pool.destroy();
    },
  };
}
